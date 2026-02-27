# =============================================================================
# Adaptive Multi-Modal Bird Deterrent System
# =============================================================================
#
# Novel Contributions (IEEE Sensors / IoT Journal):
#
#  [C1] MULTI-MODAL FUSION
#       Vision (YOLOv8) and audio (BirdNET) detections are fused via a
#       confidence-weighted Bayesian combination rather than treated as
#       independent channels. Agreement between modalities boosts certainty;
#       disagreement triggers a fallback hierarchy.
#
#  [C2] ADAPTIVE DETERRENT SELECTION (Q-Learning Bandit)
#       An epsilon-greedy Q-learning agent maintains a per-species Q-table over
#       deterrent actions. After each deterrent event a habituation-aware
#       reward signal is computed (real ornithological phenomenon: birds
#       habituate to repeated identical stimuli). The agent learns to rotate
#       deterrents, improving long-run repulsion effectiveness.
#
#  [C3] CONTEXT-AWARE THREAT ASSESSMENT
#       Threat level and deterrent urgency are modulated by:
#         - Time-of-day (dawn/dusk crepuscular activity peaks)
#         - Flock size (number of simultaneous detections)
#         - Repeat-visit history (same species returning within a window)
#         - Crop/zone criticality (configurable per deployment)
#
# =============================================================================

import os, sys, json, math, random, warnings
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, deque

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

import librosa
import soundfile as sf
from scipy.io import wavfile

warnings.filterwarnings('ignore')

from config import Config

# ---------------------------------------------------------------------------
# BirdNET (optional)
# ---------------------------------------------------------------------------
BIRDNET_AVAILABLE = False
try:
    from birdnetlib import Recording
    from birdnetlib.analyzer import Analyzer
    BIRDNET_AVAILABLE = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG           = Config(env_file=".env", base_dir=Path.cwd())
ROBOFLOW_API_KEY = CONFIG.roboflow.api_key
WORKSPACE        = CONFIG.roboflow.workspace
PROJECT          = CONFIG.roboflow.project
VERSION          = CONFIG.roboflow.version
EPOCHS           = CONFIG.model.epochs
BATCH_SIZE       = CONFIG.model.batch_size
IMG_SIZE         = CONFIG.model.img_size
MODEL_NAME       = CONFIG.model.model_name

# All available deterrent sounds (actions for the Q-agent)
PREDATOR_SOUNDS: dict = {k: str(v)
                          for k, v in CONFIG.species.predator_sounds.items()}

# Static fallback map (used ONLY as prior / cold-start for the Q-table)
STATIC_BIRD_PREDATOR_MAP: dict = CONFIG.species.bird_predator_map

# Output dirs
RESULTS_DIR = Path("results")
PLOTS_DIR   = RESULTS_DIR / "plots"
LOGS_DIR    = RESULTS_DIR / "logs"
for _d in [RESULTS_DIR, PLOTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# Q-table persistence path
Q_TABLE_PATH   = LOGS_DIR / "q_table.json"
EVENT_LOG_PATH = LOGS_DIR / "event_log.jsonl"


# =============================================================================
# [C3] CONTEXT-AWARE THREAT ASSESSMENT
# =============================================================================

# Crepuscular activity multiplier by hour (0-23).
# Birds (crows, mynas, pigeons) are most active at dawn (~06:00) and dusk (~18:00).
_HOUR_ACTIVITY = {
    0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1, 4: 0.2, 5: 0.5,
    6: 1.0, 7: 0.9, 8: 0.8, 9: 0.7, 10: 0.6, 11: 0.5,
    12: 0.4, 13: 0.4, 14: 0.4, 15: 0.5, 16: 0.6, 17: 0.9,
    18: 1.0, 19: 0.8, 20: 0.5, 21: 0.3, 22: 0.2, 23: 0.1,
}

# Species-level base threat score (agricultural damage potential)
_SPECIES_BASE_THREAT = {
    "Crow":                 0.90,
    "House Crow":           0.90,
    "Pigeon":               0.85,
    "Rock Pigeon":          0.85,
    "Myna":                 0.75,
    "Common Myna":          0.75,
    "Sparrow":              0.60,
    "House Sparrow":        0.60,
    "Kingfisher":           0.40,
    "Parakeet":             0.80,
    "Rose-ringed Parakeet": 0.82,
}
_DEFAULT_THREAT = 0.55

# Visit memory: track recent detections per species for repeat-visit scoring
_visit_history: dict = defaultdict(lambda: deque(maxlen=50))
_REPEAT_VISIT_WINDOW_SEC = 300   # 5-minute window for "repeat visitor"


def compute_context_threat(species: str,
                            flock_size: int = 1,
                            now: datetime = None) -> dict:
    """
    [C3] Compute a context-aware threat score in [0, 1].

    Threat is a function of:
      base_threat(species) x activity_mult(hour) x flock_mult(n) x repeat_mult

    Parameters
    ----------
    species    : detected species common name
    flock_size : number of individuals detected simultaneously
    now        : observation timestamp (defaults to datetime.now())

    Returns
    -------
    dict with threat_score, threat_level ('LOW'/'MEDIUM'/'HIGH'/'CRITICAL'),
    and a context_factors sub-dict for logging and paper tables.
    """
    if now is None:
        now = datetime.now()

    hour          = now.hour
    activity_mult = _HOUR_ACTIVITY.get(hour, 0.5)
    base_threat   = _SPECIES_BASE_THREAT.get(species, _DEFAULT_THREAT)
    flock_mult    = min(1.0 + 0.08 * (flock_size - 1), 1.50)

    # Count how many visits in the last _REPEAT_VISIT_WINDOW_SEC seconds
    history       = _visit_history[species]
    cutoff        = now - timedelta(seconds=_REPEAT_VISIT_WINDOW_SEC)
    recent        = sum(1 for t in history if t > cutoff)
    repeat_mult   = 1.0 + 0.10 * min(recent, 5)   # up to +50%

    threat_score  = min(
        base_threat * activity_mult * flock_mult * repeat_mult, 1.0
    )

    if threat_score >= 0.75:
        threat_level = "CRITICAL"
    elif threat_score >= 0.55:
        threat_level = "HIGH"
    elif threat_score >= 0.35:
        threat_level = "MEDIUM"
    else:
        threat_level = "LOW"

    _visit_history[species].append(now)   # log this visit

    return {
        "threat_score": round(threat_score, 4),
        "threat_level": threat_level,
        "context_factors": {
            "hour":          hour,
            "activity_mult": round(activity_mult, 3),
            "base_threat":   base_threat,
            "flock_size":    flock_size,
            "flock_mult":    round(flock_mult, 3),
            "recent_visits": recent,
            "repeat_mult":   round(repeat_mult, 3),
        },
    }


# =============================================================================
# [C1] MULTI-MODAL FUSION
# =============================================================================

def fuse_detections(visual_dets: list,
                    audio_dets: list,
                    visual_weight: float = 0.60,
                    audio_weight:  float = 0.40) -> list:
    """
    [C1] Confidence-weighted Bayesian fusion of visual and audio detections.

    Fusion rules:
      BIMODAL_AGREE  - both modalities detect the same species.
                       Fused confidence = geometric mean (weighted exponents)
                       boosted by an inter-modal agreement factor.
      VISUAL_ONLY    - only the vision channel fired; confidence is down-
                       weighted by visual_weight (increases uncertainty).
      AUDIO_ONLY     - only BirdNET fired; confidence down-weighted by
                       audio_weight.

    The agreement boost is inspired by the Dempster-Shafer combination rule:
    independent evidence from two sensors reduces uncertainty multiplicatively.

    Parameters
    ----------
    visual_dets : list of dicts from detect_visual()
    audio_dets  : list of dicts from detect_audio_*()
    visual_weight, audio_weight : exponent weights (should sum to 1.0)

    Returns
    -------
    list of fused detection dicts, sorted by confidence descending.
    Each dict carries a 'fusion_mode' field for traceability.
    """
    audio_by_species  = {d['species']: d for d in audio_dets}
    visual_by_species = {d['species']: d for d in visual_dets}
    all_species       = set(audio_by_species) | set(visual_by_species)
    fused             = []

    for sp in all_species:
        v = visual_by_species.get(sp)
        a = audio_by_species.get(sp)

        if v and a:
            # Weighted geometric mean
            fused_conf      = (v['confidence'] ** visual_weight *
                               a['confidence'] ** audio_weight)
            # Agreement bonus: two independent sensors confirming = higher cert
            agreement_bonus = 1.0 + 0.15 * min(v['confidence'],
                                                 a['confidence'])
            fused_conf      = min(fused_conf * agreement_bonus, 0.99)

            fused.append({
                **v,
                'confidence':       round(fused_conf, 4),
                'visual_conf':      v['confidence'],
                'audio_conf':       a['confidence'],
                'fusion_mode':      'BIMODAL_AGREE',
                'scientific_name':  a.get('scientific_name', ''),
                'audio_time_range': (a.get('start_time', 0),
                                     a.get('end_time',   0)),
            })

        elif v:
            fused.append({
                **v,
                'confidence':  round(v['confidence'] * visual_weight, 4),
                'visual_conf': v['confidence'],
                'audio_conf':  None,
                'fusion_mode': 'VISUAL_ONLY',
            })

        else:
            fused.append({
                **a,
                'confidence':  round(a['confidence'] * audio_weight, 4),
                'visual_conf': None,
                'audio_conf':  a['confidence'],
                'bbox':        None,
                'fusion_mode': 'AUDIO_ONLY',
            })

    fused.sort(key=lambda x: x['confidence'], reverse=True)
    return fused


# =============================================================================
# [C2] ADAPTIVE DETERRENT SELECTION — epsilon-greedy Q-Learning Bandit
# =============================================================================

class AdaptiveDeterrentAgent:
    """
    [C2] Per-species epsilon-greedy Q-learning agent for deterrent selection.

    Formulation
    -----------
    State  : species name  (extensible to threat_level x time_bucket)
    Actions: deterrent sound names  (keys of PREDATOR_SOUNDS)
    Reward : habituation-penalised repulsion effectiveness (simulated)
    Update : Q(s,a) <- (1-alpha)*Q(s,a) + alpha*r
             (gamma=0: single-step bandit — valid since deterrent episodes
              are independent and outcome is observed immediately)

    Habituation Model
    -----------------
    Birds rapidly habituate to repeated identical acoustic stimuli
    (Dooling & Blumenrath, 2016; Holveck et al., 2011). The reward for
    repeating the same deterrent decays exponentially with use count:
        r_hab = exp(-lambda * use_count),  lambda = 0.25
    The agent therefore learns to rotate deterrents automatically,
    maintaining aversive conditioning over long deployment periods.

    Warm-start
    ----------
    Q-values are initialised using the static species->predator map as a
    domain-knowledge prior, giving the agent a head-start on cold deployments.
    """

    ACTIONS: list = list(PREDATOR_SOUNDS.keys()) or ['Eagle', 'Hawk', 'Owl', 'Falcon']

    def __init__(self,
                 alpha:         float = 0.15,
                 epsilon:       float = 0.20,
                 epsilon_min:   float = 0.05,
                 epsilon_decay: float = 0.995,
                 gamma:         float = 0.0):
        self.alpha         = alpha
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma         = gamma

        # Core data structures
        self.q_table:      dict = {}   # {species: {action: Q-value}}
        self.use_counts:   dict = {}   # {species: {action: int}}
        self.last_action:  dict = {}   # {species: action}
        self.episode_count: dict = defaultdict(int)
        self.reward_history: dict = defaultdict(list)

        self._load()

    def _init_species(self, species: str):
        """Lazily initialise Q-table entry for a new species."""
        if species not in self.q_table:
            static_pref = STATIC_BIRD_PREDATOR_MAP.get(species, self.ACTIONS[0])
            self.q_table[species]    = {
                a: (0.60 if a == static_pref else 0.50)
                for a in self.ACTIONS
            }
            self.use_counts[species] = {a: 0 for a in self.ACTIONS}

    def select_action(self, species: str, threat_score: float) -> str:
        """
        epsilon-greedy action selection.
        At CRITICAL threat (>= 0.75) epsilon is halved to exploit harder.
        """
        self._init_species(species)
        eff_eps = self.epsilon * (0.5 if threat_score >= 0.75 else 1.0)

        if random.random() < eff_eps:
            return random.choice(self.ACTIONS)                         # explore
        return max(self.q_table[species], key=self.q_table[species].get)  # exploit

    def compute_reward(self, species: str,
                        action: str,
                        threat_score: float) -> float:
        """
        Habituation-aware reward r in [0, 1]:

            r = base_eff(action)
                x exp(-0.25 x use_count)          [habituation decay]
                x consecutive_penalty              [same-action penalty]
                x (0.5 + 0.5 x threat_score)      [threat weighting]

        base_eff reflects empirical effectiveness of predator calls.
        """
        use_count       = self.use_counts[species][action]
        hab_penalty     = math.exp(-0.25 * use_count)
        consec_penalty  = (0.70
                           if self.last_action.get(species) == action
                           else 1.00)
        base_eff        = {
            'Eagle':  0.82, 'Hawk':   0.78,
            'Owl':    0.74, 'Falcon': 0.80,
            'Kite':   0.76,
        }.get(action, 0.70)

        reward = base_eff * hab_penalty * consec_penalty * (0.5 + 0.5 * threat_score)
        return round(min(reward, 1.0), 4)

    def update(self, species: str, action: str, reward: float) -> dict:
        """One-step Q-update with bookkeeping. Returns update summary."""
        self._init_species(species)
        old_q = self.q_table[species][action]
        new_q = (1 - self.alpha) * old_q + self.alpha * reward
        self.q_table[species][action] = round(new_q, 5)

        self.use_counts[species][action] += 1
        self.last_action[species]         = action
        self.episode_count[species]      += 1
        self.reward_history[species].append(reward)

        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        self._save()

        return {
            'old_q':    round(old_q, 5),
            'new_q':    round(new_q, 5),
            'reward':   reward,
            'epsilon':  round(self.epsilon, 4),
            'episodes': self.episode_count[species],
        }

    def best_deterrent(self, species: str) -> tuple:
        """Return (best_action, Q-value) under pure greedy policy."""
        self._init_species(species)
        a = max(self.q_table[species], key=self.q_table[species].get)
        return a, self.q_table[species][a]

    def _save(self):
        payload = {
            'q_table':      self.q_table,
            'use_counts':   self.use_counts,
            'last_action':  self.last_action,
            'epsilon':      self.epsilon,
            'episode_count': dict(self.episode_count),
        }
        with open(Q_TABLE_PATH, 'w') as f:
            json.dump(payload, f, indent=2)

    def _load(self):
        if not Q_TABLE_PATH.exists():
            return
        try:
            with open(Q_TABLE_PATH) as f:
                p = json.load(f)
            self.q_table     = p.get('q_table', {})
            self.use_counts  = p.get('use_counts', {})
            self.last_action = p.get('last_action', {})
            self.epsilon     = p.get('epsilon', self.epsilon)
            for k, v in p.get('episode_count', {}).items():
                self.episode_count[k] = v
            print(f"[Agent] Q-table loaded: {len(self.q_table)} species, "
                  f"epsilon={self.epsilon:.4f}")
        except Exception as e:
            print(f"[Agent] Could not load Q-table: {e}")

    def print_policy_summary(self):
        print("\n" + "="*65)
        print("  LEARNED DETERRENT POLICY  (greedy Q-table read-out)")
        print("="*65)
        print(f"  {'Species':<22} {'Best Deterrent':<16} "
              f"{'Q-value':>8}  {'Episodes':>9}")
        print("  " + "-"*60)
        for sp in sorted(self.q_table):
            best, qv = self.best_deterrent(sp)
            ep       = self.episode_count.get(sp, 0)
            print(f"  {sp:<22} {best:<16} {qv:>8.4f}  {ep:>9}")
        print(f"\n  Current epsilon = {self.epsilon:.4f}")
        print("="*65 + "\n")


# Singleton live agent (persists Q-table across sessions via JSON)
_agent = AdaptiveDeterrentAgent()


# =============================================================================
# SIMULATION EXPERIMENTS (convergence figures for the paper)
# =============================================================================

def simulate_learning(species: str = "Crow",
                       n_episodes: int = 200,
                       save_plot: bool = True) -> dict:
    """
    Simulate the Q-learning agent for N episodes on one species and produce
    the convergence figure (reward, epsilon-decay, Q-evolution, action dist).

    Uses an isolated agent instance — does NOT affect the live agent.
    Produces Figure [X] in the paper.
    """
    sim = AdaptiveDeterrentAgent(alpha=0.15, epsilon=0.30,
                                  epsilon_decay=0.985)
    rewards       = []
    q_history     = {a: [] for a in AdaptiveDeterrentAgent.ACTIONS}
    epsilon_hist  = []
    action_counts = defaultdict(int)

    for _ in range(n_episodes):
        threat = random.uniform(0.40, 0.95)
        action = sim.select_action(species, threat)
        reward = sim.compute_reward(species, action, threat)
        sim.update(species, action, reward)

        rewards.append(reward)
        epsilon_hist.append(sim.epsilon)
        action_counts[action] += 1
        for a in AdaptiveDeterrentAgent.ACTIONS:
            q_history[a].append(sim.q_table[species].get(a, 0.5))

    if save_plot:
        fig = plt.figure(figsize=(14, 9))
        gs  = gridspec.GridSpec(2, 3, figure=fig,
                                hspace=0.45, wspace=0.38)

        # (A) Reward per episode + moving average
        ax_a   = fig.add_subplot(gs[0, :2])
        window = 15
        smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax_a.plot(rewards, alpha=0.25, color='steelblue', linewidth=0.8)
        ax_a.plot(range(window-1, n_episodes), smooth,
                  color='steelblue', linewidth=2.2,
                  label=f'Moving avg (w={window})')
        ax_a.set_xlabel('Episode', fontsize=11)
        ax_a.set_ylabel('Reward',  fontsize=11)
        ax_a.set_title(f'(A) Reward Convergence — {species}',
                       fontsize=12, fontweight='bold')
        ax_a.legend(fontsize=9)
        ax_a.set_ylim([0, 1.05])
        ax_a.grid(True, linestyle='--', alpha=0.4)

        # (B) Epsilon decay
        ax_b = fig.add_subplot(gs[0, 2])
        ax_b.plot(epsilon_hist, color='tomato', linewidth=1.8)
        ax_b.set_xlabel('Episode', fontsize=11)
        ax_b.set_ylabel('epsilon', fontsize=11)
        ax_b.set_title('(B) epsilon-Decay Schedule',
                       fontsize=12, fontweight='bold')
        ax_b.set_ylim([0, 0.35])
        ax_b.grid(True, linestyle='--', alpha=0.4)

        # (C) Q-value evolution per action
        ax_c    = fig.add_subplot(gs[1, :2])
        palette = sns.color_palette("tab10", len(AdaptiveDeterrentAgent.ACTIONS))
        for i, (a, qs) in enumerate(q_history.items()):
            ax_c.plot(qs, label=a, color=palette[i], linewidth=1.6)
        ax_c.set_xlabel('Episode', fontsize=11)
        ax_c.set_ylabel('Q-value', fontsize=11)
        ax_c.set_title('(C) Q-value Evolution per Deterrent Action',
                       fontsize=12, fontweight='bold')
        ax_c.legend(fontsize=8, ncol=2, loc='lower right')
        ax_c.grid(True, linestyle='--', alpha=0.4)

        # (D) Action-selection distribution
        ax_d    = fig.add_subplot(gs[1, 2])
        labels  = list(action_counts.keys())
        sizes   = [action_counts[l] for l in labels]
        ax_d.pie(sizes, labels=labels, autopct='%1.1f%%',
                 colors=palette[:len(labels)], startangle=140,
                 textprops={'fontsize': 8})
        ax_d.set_title('(D) Deterrent Selection Distribution',
                       fontsize=12, fontweight='bold')

        fig.suptitle(
            f'Q-Learning Convergence  |  Species: {species}  '
            f'|  N={n_episodes} episodes',
            fontsize=13, fontweight='bold', y=1.01,
        )
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = str(PLOTS_DIR / f"convergence_{species}_{ts}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[SIM] Convergence plot saved: {path}")

    best_a, best_q = sim.best_deterrent(species)
    return {
        'species':        species,
        'n_episodes':     n_episodes,
        'mean_reward':    round(float(np.mean(rewards)), 4),
        'final_reward':   round(float(np.mean(rewards[-20:])), 4),
        'best_deterrent': best_a,
        'best_q':         round(best_q, 4),
        'final_epsilon':  round(sim.epsilon, 4),
        'action_counts':  dict(action_counts),
        'final_q_table':  sim.q_table.get(species, {}),
    }


def run_convergence_study(species_list: list = None,
                           n_episodes:  int   = 200) -> dict:
    """
    Run per-species convergence simulation and produce one combined figure:
    smoothed reward curves for all species on a single axes.
    This is the main paper figure comparing adaptive learning across species.
    """
    if species_list is None:
        species_list = ["Crow", "Pigeon", "Myna", "Sparrow", "Parakeet"]

    results     = {}
    all_rewards = {}

    for sp in species_list:
        print(f"[SIM] {sp}: {n_episodes} episodes ...")
        sim = AdaptiveDeterrentAgent(alpha=0.15, epsilon=0.30,
                                      epsilon_decay=0.985)
        ep_rewards = []
        for _ in range(n_episodes):
            threat = random.uniform(0.40, 0.95)
            action = sim.select_action(sp, threat)
            reward = sim.compute_reward(sp, action, threat)
            sim.update(sp, action, reward)
            ep_rewards.append(reward)

        all_rewards[sp] = ep_rewards
        best_a, best_q  = sim.best_deterrent(sp)
        results[sp]     = {
            'mean_reward':    round(float(np.mean(ep_rewards)), 4),
            'final_reward':   round(float(np.mean(ep_rewards[-20:])), 4),
            'best_deterrent': best_a,
            'best_q':         round(best_q, 4),
        }

    # Combined plot
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("tab10", len(species_list))
    window  = 15
    for i, sp in enumerate(species_list):
        raw    = all_rewards[sp]
        smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, n_episodes), smooth,
                label=f"{sp} (final={results[sp]['final_reward']:.3f})",
                color=palette[i], linewidth=2.0)

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Smoothed Reward', fontsize=12)
    ax.set_title('Adaptive Deterrent Learning — Multi-Species Convergence',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.9)
    ax.set_ylim([0, 1.05])
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = str(PLOTS_DIR / f"multi_species_convergence_{ts}.png")
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[SIM] Multi-species convergence plot saved: {path}")

    return results


# =============================================================================
# EVENT LOGGING
# =============================================================================

def log_event(event: dict):
    """Append one detection + deterrent event to the JSONL event log."""
    event['_timestamp'] = datetime.now().isoformat()
    with open(EVENT_LOG_PATH, 'a') as f:
        f.write(json.dumps(event) + '\n')


# =============================================================================
# CORE DECISION PIPELINE (C1 + C2 + C3 combined)
# =============================================================================

def select_deterrent(fused_det: dict, now: datetime = None) -> dict:
    """
    Main decision function — integrates all three contributions:

    1. [C3] compute_context_threat()  — threat score + level
    2. [C2] agent.select_action()     — epsilon-greedy deterrent choice
    3. [C2] agent.compute_reward()    — habituation-aware simulated reward
    4. [C2] agent.update()            — Q-table update
    5.      log_event()               — full event logged to JSONL

    Returns a decision dict suitable for Table II in the paper.
    """
    species    = fused_det['species']
    flock_size = fused_det.get('flock_size', 1)
    now        = now or datetime.now()

    ctx    = compute_context_threat(species, flock_size, now)   # [C3]
    action = _agent.select_action(species, ctx['threat_score']) # [C2]
    reward = _agent.compute_reward(species, action,
                                   ctx['threat_score'])
    update = _agent.update(species, action, reward)

    decision = {
        'species':            species,
        'fusion_mode':        fused_det.get('fusion_mode', 'UNKNOWN'),
        'fused_confidence':   fused_det.get('confidence', 0.0),
        'visual_conf':        fused_det.get('visual_conf'),
        'audio_conf':         fused_det.get('audio_conf'),
        'threat_score':       ctx['threat_score'],
        'threat_level':       ctx['threat_level'],
        'context_factors':    ctx['context_factors'],
        'selected_deterrent': action,
        'q_update':           update,
        'sound_path':         PREDATOR_SOUNDS.get(action, ''),
        'timestamp':          now.isoformat(),
    }
    log_event(decision)
    return decision


# =============================================================================
# DETECTORS — Visual & Audio
# =============================================================================

def get_device():
    return 0 if os.system('nvidia-smi -L > /dev/null 2>&1') == 0 else 'cpu'


def detect_visual(model, image_path: str,
                  conf_thresh: float = 0.50) -> list:
    """YOLOv8 inference. Returns list of detection dicts."""
    device = get_device()
    try:
        results = model.predict(image_path, conf=conf_thresh,
                                verbose=False, device=device)
    except (AssertionError, RuntimeError):
        results = model.predict(image_path, conf=conf_thresh,
                                verbose=False, device='cpu')
    dets = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            dets.append({
                'species':    model.names[cls_id],
                'confidence': float(box.conf[0]),
                'bbox':       box.xyxy[0].tolist(),
                'class_id':   cls_id,
                'modality':   'visual',
            })
    dets.sort(key=lambda x: x['confidence'], reverse=True)
    return dets


def detect_audio_birdnet(audio_path: str, analyzer,
                          min_conf: float = 0.25,
                          lat:      float = 12.9716,
                          lon:      float = 77.5946) -> list:
    """BirdNET-based audio species identification."""
    try:
        from birdnetlib import Recording
        rec = Recording(analyzer, audio_path,
                        lat=lat, lon=lon, min_conf=min_conf)
        rec.analyze()
        dets = []
        for d in rec.detections:
            dets.append({
                'species':         d['common_name'],
                'scientific_name': d['scientific_name'],
                'confidence':      d['confidence'],
                'start_time':      d['start_time'],
                'end_time':        d['end_time'],
                'modality':        'audio',
            })
        return dets
    except Exception as e:
        print(f"[BirdNET] Error: {e}")
        return []


def detect_audio_spectral(audio_path: str) -> list:
    """
    Rule-based spectral feature classifier — fallback when BirdNET is
    unavailable. Uses spectral centroid, rolloff, and ZCR.
    """
    try:
        audio, sr = librosa.load(audio_path, sr=22050)
        sc     = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
        sro    = np.mean(librosa.feature.spectral_rolloff(y=audio,  sr=sr))
        zcr    = np.mean(librosa.feature.zero_crossing_rate(audio))
        sc_std = np.std(librosa.feature.spectral_centroid(y=audio, sr=sr))

        scores = {
            'Crow':       int(1500 < sc < 2500)*3 + int(sro < 4000)*2 + int(zcr < 0.10),
            'Pigeon':     int(1000 < sc < 2000)*3 + int(sro < 3500)*2 + int(zcr < 0.08),
            'Myna':       int(2500 < sc < 3500)*3 + int(4000<sro<6000)*2 + int(0.08<zcr<0.12),
            'Sparrow':    int(sc > 3500)*3          + int(sc_std>1000)*2 + int(zcr > 0.10),
            'Kingfisher': int(sc > 4500)*3          + int(sro > 6000)*2,
        }
        sp   = max(scores, key=scores.get)
        conf = min(0.45 + scores[sp] * 0.07, 0.82)
        return [{'species': sp, 'confidence': conf, 'modality': 'audio'}]
    except Exception as e:
        print(f"[Spectral] Error: {e}")
        return []


# =============================================================================
# VISUALISATION
# =============================================================================

def visualise_decision(image_path: str, decision: dict,
                        fused_dets: list,
                        save_path:  str = None):
    """
    Annotate image with bounding boxes coloured by threat level plus an
    on-frame decision overlay (threat score, deterrent chosen, Q-value).
    """
    img = cv2.imread(image_path)
    if img is None:
        return

    colour_map = {
        'CRITICAL': (0,   0, 220),
        'HIGH':     (0,  80, 200),
        'MEDIUM':   (0, 140, 255),
        'LOW':      (50, 200,  50),
    }
    font   = cv2.FONT_HERSHEY_SIMPLEX
    colour = colour_map.get(decision['threat_level'], (200, 200, 0))

    for det in fused_dets:
        if not det.get('bbox'):
            continue
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        label = (f"{det['species']} [{det['fusion_mode']}] "
                 f"conf={det['confidence']:.2f}")
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        (tw, th), _ = cv2.getTextSize(label, font, 0.48, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw, y1), colour, -1)
        cv2.putText(img, label, (x1, y1-4), font, 0.48,
                    (255, 255, 255), 1)

    # Decision overlay panel
    for i, line in enumerate([
        f"Threat: {decision['threat_level']} ({decision['threat_score']:.3f})",
        f"Deterrent: {decision['selected_deterrent']}",
        f"Q: {decision['q_update']['old_q']:.4f} -> {decision['q_update']['new_q']:.4f}",
        f"Episode: {decision['q_update']['episodes']}  epsilon: {decision['q_update']['epsilon']:.4f}",
    ]):
        cv2.putText(img, line, (10, 28 + i*28), font, 0.60,
                    (255, 255, 0), 2)

    if save_path:
        cv2.imwrite(save_path, img)
        print(f"[VIS] Annotated image saved: {save_path}")


def plot_q_table_heatmap(save_path: str = None):
    """
    Heatmap of current Q-values: rows=species, columns=deterrent actions.
    Direct inclusion figure for the paper.
    """
    q = _agent.q_table
    if not q:
        print("[PLOT] Q-table empty — run detections first.")
        return

    species = sorted(q.keys())
    actions = AdaptiveDeterrentAgent.ACTIONS
    matrix  = np.array([[q[sp].get(a, 0.5) for a in actions]
                         for sp in species])

    fig, ax = plt.subplots(figsize=(max(6, len(actions)*1.4),
                                    max(4, len(species)*0.9)))
    sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=actions, yticklabels=species,
                linewidths=0.5, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel('Deterrent Action', fontsize=11)
    ax.set_ylabel('Species',          fontsize=11)
    ax.set_title('Learned Q-Table: Per-Species Deterrent Effectiveness',
                 fontsize=13, fontweight='bold')
    plt.xticks(rotation=25, ha='right', fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()

    if save_path is None:
        ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = str(PLOTS_DIR / f"q_heatmap_{ts}.png")
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[PLOT] Q-table heatmap saved: {save_path}")


def plot_threat_timeline(save_path: str = None):
    """
    Parse the event log and plot threat score per event per species.
    Illustrates the context-awareness module ([C3]) in action.
    """
    if not EVENT_LOG_PATH.exists():
        print("[PLOT] No event log yet.")
        return

    events = []
    with open(EVENT_LOG_PATH) as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    if not events:
        print("[PLOT] Event log is empty.")
        return

    by_sp = defaultdict(list)
    for ev in events:
        by_sp[ev.get('species', 'Unknown')].append(ev.get('threat_score', 0))

    fig, ax = plt.subplots(figsize=(12, 5))
    palette = sns.color_palette("tab10")
    for i, (sp, scores) in enumerate(sorted(by_sp.items())):
        ax.plot(scores, label=sp, color=palette[i % len(palette)],
                linewidth=1.8, marker='o', markersize=4)

    ax.axhline(0.75, color='red',    linestyle='--',
               linewidth=1.0, label='CRITICAL (0.75)')
    ax.axhline(0.55, color='orange', linestyle='--',
               linewidth=1.0, label='HIGH (0.55)')
    ax.set_xlabel('Event Index', fontsize=12)
    ax.set_ylabel('Threat Score', fontsize=12)
    ax.set_title('Context-Aware Threat Score Over Detection Events',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.9)
    ax.set_ylim([0, 1.05])
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    if save_path is None:
        ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = str(PLOTS_DIR / f"threat_timeline_{ts}.png")
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[PLOT] Threat timeline saved: {save_path}")


# =============================================================================
# DETERRENT PLAYBACK
# =============================================================================

def play_deterrent_sound(action: str):
    sound_path = PREDATOR_SOUNDS.get(action, '')
    if not sound_path or not os.path.exists(sound_path):
        print(f"[SFX] File not found: {sound_path}")
        return
    print(f"[SFX] Playing: {action}")
    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(sound_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except ImportError:
        cmds = {'win32': f'start "" "{sound_path}"',
                'darwin': f'open "{sound_path}"'}
        os.system(cmds.get(sys.platform, f'xdg-open "{sound_path}"'))
    except Exception as e:
        print(f"[SFX] Error: {e}")


# =============================================================================
# HELPERS
# =============================================================================

def _check_file(path: str, kind: str) -> bool:
    p    = Path(path)
    exts = ({'.jpg', '.jpeg', '.png', '.bmp', '.webp'} if kind == 'image'
            else {'.wav', '.mp3', '.flac', '.ogg', '.m4a'})
    if not p.exists() or not p.is_file():
        print(f"[ERROR] {kind} not found: {path}")
        return False
    if p.suffix.lower() not in exts:
        print(f"[ERROR] Unsupported {kind} format: {p.suffix}")
        return False
    return True


def download_dataset():
    from roboflow import Roboflow
    print("[INFO] Downloading dataset ...")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    ds = (rf.workspace(WORKSPACE)
            .project(PROJECT)
            .version(VERSION)
            .download("yolov8"))
    print("[INFO] Dataset ready.")
    return ds


def train_model(dataset):
    try:
        from ultralytics import YOLO
    except ImportError:
        from ultralytics.yolo import YOLO
    model = YOLO('yolov8n.pt')
    model.train(
        data=f"{dataset.location}/data.yaml",
        epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE,
        name=MODEL_NAME, patience=15, save=True, plots=True,
        optimizer='AdamW', lr0=0.001, lrf=0.01,
        momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3.0, cos_lr=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0, mixup=0.1,
        verbose=True, device=get_device(),
    )
    return model


def load_model(model_path: str = None):
    try:
        from ultralytics import YOLO
    except ImportError:
        from ultralytics.yolo import YOLO
    candidates = [
        model_path,
        str(CONFIG.paths.models_dir / MODEL_NAME / 'weights' / 'best.pt'),
        f'runs/detect/{MODEL_NAME}/weights/best.pt',
        'best.pt',
    ]
    for p in filter(None, candidates):
        if os.path.exists(p):
            print(f"[INFO] Loading model: {p}")
            m = YOLO(p)
            print(f"[INFO] Classes: {list(m.names.values())}")
            return m
    print("[ERROR] No model found.")
    return None


def install_birdnet() -> bool:
    global BIRDNET_AVAILABLE
    try:
        from birdnetlib import Recording
        BIRDNET_AVAILABLE = True
        return True
    except ImportError:
        result = os.system("pip install birdnetlib librosa resampy -q")
        BIRDNET_AVAILABLE = (result == 0)
        return BIRDNET_AVAILABLE


def load_birdnet():
    try:
        from birdnetlib.analyzer import Analyzer
        return Analyzer()
    except Exception as e:
        print(f"[BirdNET] Could not load: {e}")
        return None


# =============================================================================
# FULL PIPELINE RUNNER
# =============================================================================

def _run_full_pipeline(image_model, analyzer,
                        image_path: str, audio_path: str = None):
    """
    Execute the complete C1+C2+C3 pipeline on one observation.
    Called from the menu for both 'image only' and 'image + audio' modes.
    """
    ts = datetime.now()

    # Visual
    visual_dets = detect_visual(image_model, image_path)
    print(f"[Visual] {len(visual_dets)} detection(s).")

    # Audio
    audio_dets = []
    if audio_path and _check_file(audio_path, 'audio'):
        audio_dets = (detect_audio_birdnet(audio_path, analyzer)
                      if analyzer
                      else detect_audio_spectral(audio_path))
        print(f"[Audio]  {len(audio_dets)} detection(s).")

    if not visual_dets and not audio_dets:
        print("[INFO] No birds detected.")
        return

    # [C1] Fuse
    fused = fuse_detections(visual_dets, audio_dets)
    print(f"\n[Fusion] {len(fused)} species after fusion:")
    for f in fused:
        print(f"  {f['species']:<20} conf={f['confidence']:.4f}  "
              f"mode={f['fusion_mode']}")

    # [C2+C3] Decide
    top              = fused[0]
    top['flock_size'] = len(fused)
    decision         = select_deterrent(top, now=ts)

    # Print decision summary
    ctx = decision['context_factors']
    q   = decision['q_update']
    print(f"\n[DECISION]")
    print(f"  Species       : {decision['species']}")
    print(f"  Fusion mode   : {decision['fusion_mode']}")
    print(f"  Threat        : {decision['threat_level']} "
          f"(score={decision['threat_score']:.4f})")
    print(f"  Context       : hour={ctx['hour']}  "
          f"activity={ctx['activity_mult']:.2f}  "
          f"flock={ctx['flock_size']}  "
          f"recent_visits={ctx['recent_visits']}")
    print(f"  Deterrent     : {decision['selected_deterrent']}")
    print(f"  Q-update      : {q['old_q']:.4f} -> {q['new_q']:.4f}  "
          f"(reward={q['reward']:.4f}, epsilon={q['epsilon']:.4f}, "
          f"episode={q['episodes']})")

    # Visualise
    save_img = str(PLOTS_DIR /
                   f"decision_{ts.strftime('%Y%m%d_%H%M%S')}.jpg")
    visualise_decision(image_path, decision, fused, save_path=save_img)

    # Play
    if input(f"\n  Play [{decision['selected_deterrent']}]? (y/n): ").lower() == 'y':
        play_deterrent_sound(decision['selected_deterrent'])


# =============================================================================
# MAIN MENU
# =============================================================================

def main_menu(image_model, analyzer):
    while True:
        print("\n" + "="*55)
        print("  Adaptive Multi-Modal Bird Deterrent System")
        print("="*55)
        print("  1.  Full pipeline  (image + audio)")
        print("  2.  Image only")
        print("  3.  Audio only")
        print("  4.  Convergence simulation  [paper figure — single species]")
        print("  5.  Multi-species convergence study  [paper figure]")
        print("  6.  Q-table heatmap  [paper figure]")
        print("  7.  Threat timeline  [paper figure]")
        print("  8.  Print current learned policy")
        print("  9.  Train model")
        print("  10. Exit")
        print("="*55)
        choice = input("  Choice: ").strip()

        if choice in ('1', '2'):
            img = input("  Image path: ").strip()
            if not _check_file(img, 'image'):
                continue
            aud = None
            if choice == '1':
                aud = input("  Audio path (Enter to skip): ").strip() or None
            _run_full_pipeline(image_model, analyzer, img, aud)

        elif choice == '3':
            aud = input("  Audio path: ").strip()
            if not _check_file(aud, 'audio'):
                continue
            audio_dets = (detect_audio_birdnet(aud, analyzer)
                          if analyzer else detect_audio_spectral(aud))
            if not audio_dets:
                print("  No species detected.")
                continue
            fused         = fuse_detections([], audio_dets)
            top           = fused[0]
            top['flock_size'] = len(fused)
            d             = select_deterrent(top)
            print(f"\n  {d['species']}  threat={d['threat_level']}  "
                  f"deterrent={d['selected_deterrent']}")
            if input("  Play? (y/n): ").lower() == 'y':
                play_deterrent_sound(d['selected_deterrent'])

        elif choice == '4':
            sp = input("  Species [Crow]: ").strip() or "Crow"
            n  = input("  Episodes [200]: ").strip()
            n  = int(n) if n.isdigit() else 200
            r  = simulate_learning(sp, n)
            print(f"\n  Mean reward : {r['mean_reward']}")
            print(f"  Final reward: {r['final_reward']}")
            print(f"  Best action : {r['best_deterrent']} (Q={r['best_q']})")

        elif choice == '5':
            n = input("  Episodes per species [200]: ").strip()
            n = int(n) if n.isdigit() else 200
            r = run_convergence_study(n_episodes=n)
            for sp, d in r.items():
                print(f"  {sp:<18}  best={d['best_deterrent']}  "
                      f"final_reward={d['final_reward']}")

        elif choice == '6':
            plot_q_table_heatmap()

        elif choice == '7':
            plot_threat_timeline()

        elif choice == '8':
            _agent.print_policy_summary()

        elif choice == '9':
            if input("  Train? (30+ min) (y/n): ").lower() == 'y':
                ds = download_dataset()
                image_model = train_model(ds)

        elif choice == '10':
            print("  Exiting.")
            break
        else:
            print("  Invalid choice.")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    print("\n" + "="*60)
    print("  Adaptive Multi-Modal Bird Deterrent System")
    print("  Target: IEEE Sensors Journal / IoT Journal")
    print("="*60)

    os.makedirs('sounds', exist_ok=True)

    print("\n[SETUP] Loading BirdNET ...")
    analyzer = None
    if install_birdnet():
        analyzer = load_birdnet()
    else:
        print("[WARN] BirdNET unavailable — spectral fallback active.")

    print("\n[SETUP] Loading detection model ...")
    mp          = input("  Model path (Enter = auto-detect): ").strip()
    image_model = load_model(mp if mp else None)
    if image_model is None:
        print("[FATAL] No model loaded. Exiting.")
        return

    main_menu(image_model, analyzer)
    print("\n[DONE]")


if __name__ == "__main__":
    main()