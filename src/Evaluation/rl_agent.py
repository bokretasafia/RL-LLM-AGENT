"""
RL Customer Support Agent — v3 (All Issues Fixed)
==================================================

FIXES FROM v2 ANALYSIS:
A. Sentiment-gated resolve mask: resolve is blocked when sentiment is angry/very_angry
   AND fewer than 2 apologize actions taken — prevents bill_001-style premature resolves.

B. LR scheduling: cosine decay from 3e-4 → 5e-5 starting at episode 1500, preventing
   the catastrophic collapse observed at episode ~4100.

C. State encoder upgrade: replaces coarse TF-IDF+random-projection with a richer
   feature set — individual slot presence flags (all slots, not just first 5),
   per-slot TF-IDF signal, and a scenario-fingerprint hash — so the agent can
   distinguish scenarios within the same issue type.

D. Held-out eval split: 20% of scenarios reserved as a test set, never seen during
   training. evaluate() now reports both train-set and held-out metrics.

E. Gradient variance fix: BATCH_SIZE raised to 64 and value loss uses Huber instead
   of MSE to reduce sensitivity to reward outliers that were causing loss spikes.

F. tool_query / greet resurrection guard: a small exploration bonus is injected for
   rarely-used actions (usage < 1% of total) to prevent permanent action death.

G. Stable episode-length convergence: added an "efficiency bonus" (+0.3) when resolve
   or escalate fires in ≤ MAX_TURNS//2 turns with slots filled — encourages shorter,
   decisive episodes and reduces length oscillation.

CARRIED OVER (unchanged from v2):
1–20. All prior bug fixes and reward re-balancing from the v2 header.
"""

import json, os, random, math, copy
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ["greet", "ask_info", "confirm_details", "provide_info",
           "tool_query", "resolve", "escalate", "apologize", "end_chat"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
NUM_ACTIONS   = len(ACTIONS)

SENTIMENTS  = ["neutral", "frustrated", "angry", "very_angry", "satisfied"]
SENT_TO_IDX = {s: i for i, s in enumerate(SENTIMENTS)}

ISSUE_TYPES = [
    "delivery_issue", "shipping_damage", "billing_error", "fraud_report",
    "account_access", "account_management", "product_defect",
    "technical_support", "refund_request", "product_inquiry", "response_delay"
]
ISSUE_TO_IDX = {it: i for i, it in enumerate(ISSUE_TYPES)}

MAX_TURNS     = 8
VOCAB_SIZE    = 400          # FIX C: larger vocab for richer TF-IDF
UTTERANCE_DIM = 64           # FIX C: wider projection
MAX_SLOTS     = 5            # max slots any issue type needs

# STATE_DIM: utterance(64) + issue_onehot(11) + sent_onehot(5) + struct(6)
#            + last_action(9) + repeat(1) + slot_flags(5) + slot_tfidf(5)
#            + scenario_fp(4) = 110
STATE_DIM  = UTTERANCE_DIM + len(ISSUE_TYPES) + len(SENTIMENTS) + 6 + NUM_ACTIONS + 1 + MAX_SLOTS + MAX_SLOTS + 4
HIDDEN_DIM = 256

# PPO Hyperparameters
LR                 = 3e-4
LR_MIN             = 5e-5        # FIX B: floor for cosine decay
LR_WARMDOWN_START  = 1500        # FIX B: episode to begin decay
GAMMA              = 0.95
GAE_LAMBDA         = 0.95
CLIP_EPS           = 0.2
ENTROPY_COEF_START = 0.05
ENTROPY_COEF_END   = 0.01
VALUE_COEF         = 0.5
MAX_GRAD_NORM      = 0.5
EPOCHS_PER_UPDATE  = 4
BATCH_SIZE         = 64          # FIX E: was 32
NUM_EPISODES       = 5000
EVAL_EVERY         = 50
HOLDOUT_FRAC       = 0.20        # FIX D: 20% held-out

# ─────────────────────────────────────────────────────────────────────────────
# 1. REWARD FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
REQUIRED_SLOTS = {
    "delivery_issue":      ["order_id", "delivery_date", "address", "carrier"],
    "shipping_damage":     ["order_id", "item_name", "damage_description", "photo_provided"],
    "billing_error":       ["account_id", "charge_amount", "charge_date", "transaction_id"],
    "fraud_report":        ["account_id", "incident_date", "unauthorized_amount", "account_secured"],
    "account_access":      ["account_email", "account_id", "verification_method", "lockout_reason"],
    "account_management":  ["account_id", "current_plan", "requested_change", "effective_date"],
    "product_defect":      ["order_id", "item_name", "defect_description", "purchase_date"],
    "technical_support":   ["product_name", "error_message", "platform", "steps_to_reproduce", "severity"],
    "refund_request":      ["order_id", "purchase_date", "refund_reason", "refund_amount"],
    "product_inquiry":     ["product_name", "specific_feature", "use_case"],
    "response_delay":      ["ticket_id", "original_issue", "wait_days"],
}

MUST_ESCALATE        = {"fraud_report"}
# delivery_issue with angry/very_angry sentiment should be escalated (not resolved directly)
ESCALATE_IF_ANGRY    = {"delivery_issue"}
APOLOGIZE_FIRST      = {"shipping_damage", "fraud_report", "product_defect", "response_delay"}
APOLOGIZE_BEFORE_RESOLVE = {"shipping_damage", "product_defect", "fraud_report", "response_delay"}


def compute_reward(action: str, state: dict, next_state: dict, done: bool,
                   ep_action_counts: dict, prev_slot_fill: float,
                   ep_apologized: bool = False) -> float:
    reward    = 0.0
    intent    = state["dst"]["intent"]
    slots     = state["dst"]["slots"]
    sentiment = state["sentiment"]
    turn      = state["turn_count"]
    next_sent = next_state["sentiment"] if next_state else sentiment

    filled       = set(slots.keys())
    required     = set(REQUIRED_SLOTS.get(intent, []))
    slots_filled = required.issubset(filled)
    fill_ratio   = len([k for k in required if k in filled]) / max(len(required), 1)

    next_slots = next_state["dst"]["slots"] if next_state else slots
    next_fill  = len([k for k in required if k in next_slots]) / max(len(required), 1)
    slot_delta = next_fill - prev_slot_fill

    # Apology count from ep_action_counts
    apol_count = ep_action_counts.get("apologize", 0)

    # Per-step cost
    reward -= 0.1

    # Loop penalty
    action_repeat = ep_action_counts.get(action, 0)
    if action_repeat >= 2:
        reward -= 0.4 * (action_repeat - 1)

    # ── Terminal actions ─────────────────────────────────────────────────────
    # Check if this issue+sentiment combo should be escalated instead of resolved
    should_escalate = (intent in MUST_ESCALATE) or \
                      (intent in ESCALATE_IF_ANGRY and sentiment in ("angry", "very_angry"))

    if action == "resolve":
        if not slots_filled:
            reward += -5.0
        elif should_escalate:
            reward += -5.0
        elif next_sent == "satisfied":
            anger_bonus = SENT_TO_IDX.get(sentiment, 0) * 0.3
            reward += 3.0 + anger_bonus
            # FIX G: efficiency bonus for fast resolution
            if turn <= MAX_TURNS // 2:
                reward += 0.3
        elif next_sent == "neutral":
            reward += 2.0
            if turn <= MAX_TURNS // 2:
                reward += 0.3
        else:
            reward += -1.5

    elif action == "escalate":
        if intent in MUST_ESCALATE and slots_filled:
            reward += 3.0
            if turn <= MAX_TURNS // 2:    # FIX G
                reward += 0.3
        elif intent in MUST_ESCALATE and not slots_filled:
            reward += 0.5
        elif intent in ESCALATE_IF_ANGRY and sentiment in ("angry", "very_angry") and slots_filled:
            reward += 3.0   # treat same as MUST_ESCALATE for angry delivery
            if turn <= MAX_TURNS // 2:
                reward += 0.3
        elif intent in ESCALATE_IF_ANGRY and sentiment in ("angry", "very_angry") and not slots_filled:
            reward += 0.5
        elif slots_filled and sentiment in ("angry", "very_angry") and turn > 3:
            reward += 2.0
        elif slots_filled and turn > 2:
            reward += 1.0
        else:
            reward += -0.5

    elif action == "end_chat":
        if next_sent == "satisfied":
            reward += 1.5
        elif not slots_filled:
            reward += -3.0
        else:
            reward += -1.0

    # ── Information gathering ────────────────────────────────────────────────
    elif action == "ask_info":
        if slot_delta > 0:
            reward += 1.0 * slot_delta
        elif len(filled) == 0 and turn <= 2:
            reward += 0.4
        elif slots_filled:
            reward += -0.3

    elif action == "confirm_details":
        if slots_filled:
            reward += 0.5
        elif fill_ratio >= 0.5:
            reward += 0.6
        elif fill_ratio > 0:
            reward += 0.2
        else:
            reward += -0.2

    # ── Support actions ──────────────────────────────────────────────────────
    elif action == "tool_query":
        if slots_filled:
            reward += 0.0
        elif slot_delta > 0:
            reward += 0.3
        elif fill_ratio >= 0.5:
            reward += 0.2
        else:
            reward += -0.2

    elif action == "provide_info":
        if slot_delta > 0:
            reward += 0.4
        elif slots_filled and ep_action_counts.get("provide_info", 0) >= 2:
            reward += -0.5   # penalize only repeated provide_info when slots done
        elif slots_filled:
            reward += 0.2

    elif action == "apologize":
        # Valid 2nd apology: slots full, still angry/very_angry, need to unlock resolve gate
        if slots_filled and sentiment in ("angry", "very_angry") and apol_count < 2:
            reward += 0.4
        # Redundant: already apologized twice with slots full — resolve now
        elif slots_filled and apol_count >= 2:
            reward += -0.6
        # Redundant: slots full, calm, already apologized once — just resolve
        elif slots_filled and sentiment in ("neutral", "frustrated") and apol_count >= 1:
            reward += -0.5
        elif sentiment in ("angry", "very_angry"):
            reward += 0.6
        elif intent in APOLOGIZE_FIRST and turn == 1:
            reward += 1.0
        elif ep_action_counts.get("apologize", 0) >= 2:
            reward += -0.3

    elif action == "greet":
        if turn == 1:
            reward += 0.5
        else:
            reward += -1.0

    # ── Sentiment shaping ───────────────────────────────────────────────────
    sent_before = SENT_TO_IDX.get(sentiment, 2)
    sent_after  = SENT_TO_IDX.get(next_sent, 2)
    delta = sent_before - sent_after
    reward += delta * 0.2

    if done and next_sent == "satisfied" and turn <= 5:
        reward += 0.5

    if turn >= MAX_TURNS and not done:
        reward += -3.0

    return round(reward, 4)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────

class CustomerSupportEnv:
    def __init__(self, data_path: str, holdout_frac: float = HOLDOUT_FRAC):
        with open(data_path, encoding="utf-8") as f:
            all_scenarios = json.load(f)

        # FIX D: stratified holdout split per issue type
        random.seed(99)
        self._train_scenarios  = []
        self._holdout_scenarios = []
        by_issue = defaultdict(list)
        for s in all_scenarios:
            by_issue[s["issue_type"]].append(s)
        for issue, group in by_issue.items():
            random.shuffle(group)
            n_hold = max(1, int(len(group) * holdout_frac))
            self._holdout_scenarios.extend(group[:n_hold])
            self._train_scenarios.extend(group[n_hold:])
        random.seed()   # re-randomise for training

        self.scenarios = self._train_scenarios  # active pool (switched for eval)
        self.scenario  = None
        self.state     = None
        self.episode_history = []

        self._train_groups   = self._group_by_issue(self._train_scenarios)
        self._holdout_groups = self._group_by_issue(self._holdout_scenarios)
        self._issue_groups   = self._train_groups  # alias

        print(f"Dataset split → train: {len(self._train_scenarios)}  "
              f"holdout: {len(self._holdout_scenarios)}")

    @staticmethod
    def _group_by_issue(scenarios):
        groups = defaultdict(list)
        for s in scenarios:
            groups[s["issue_type"]].append(s)
        return groups

    def reset(self, curriculum_phase: int = 0,
              use_holdout: bool = False) -> dict:
        if use_holdout:
            pool_groups = self._holdout_groups
        elif curriculum_phase == 0:
            easy_groups = defaultdict(list)
            for s in self._train_scenarios:
                if s["initial_state"]["sentiment"] in ("neutral", "frustrated"):
                    easy_groups[s["issue_type"]].append(s)
            pool_groups = easy_groups if any(easy_groups.values()) else self._train_groups
        else:
            pool_groups = self._train_groups

        issue = random.choice([k for k, v in pool_groups.items() if v])
        self.scenario        = random.choice(pool_groups[issue])
        self.state           = copy.deepcopy(self.scenario["initial_state"])
        self.episode_history = []
        return copy.deepcopy(self.state)

    def step(self, action: str, ep_action_counts: dict, prev_slot_fill: float,
             ep_apologized: bool = False):
        assert action in ACTIONS, f"Invalid action: {action}"
        scenario      = self.scenario
        current_state = self.state
        turn          = current_state["turn_count"]

        customer_reply = scenario["customer_replies"].get(action, "")
        new_sentiment  = scenario["sentiment_transitions"].get(action, current_state["sentiment"])
        is_done        = scenario["done_conditions"].get(action, False)

        next_state = self._build_next_state(
            current_state, action, customer_reply, new_sentiment,
            scenario.get("slots_after_reply", {}).get(action, {})
        )

        if next_state["turn_count"] >= MAX_TURNS:
            is_done = True

        reward = compute_reward(action, current_state, next_state, is_done,
                                ep_action_counts, prev_slot_fill, ep_apologized)

        self.state = next_state
        self.episode_history.append((action, reward))

        info = {
            "customer_reply": customer_reply,
            "scenario_id":    scenario.get("scenario_id", "unknown"),
            "issue_type":     scenario.get("issue_type", "unknown"),
        }
        return copy.deepcopy(next_state), reward, is_done, info

    def _build_next_state(self, state, action, customer_reply, new_sentiment, new_slots):
        utterances = list(state["utterances"])
        utterances.append(f"A: {action}")
        if customer_reply:
            utterances.append(f"U: {customer_reply}")
        utterances = utterances[-4:]

        updated_slots = dict(state["dst"]["slots"])
        if new_slots:
            updated_slots.update(new_slots)

        return {
            "utterances": utterances,
            "dst": {"intent": state["dst"]["intent"], "slots": updated_slots},
            "turn_count": state["turn_count"] + 1,
            "sentiment":  new_sentiment,
            "cust_id":    state["cust_id"]
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. STATE ENCODER  (FIX C: richer features for scenario-level differentiation)
# ─────────────────────────────────────────────────────────────────────────────

class StateEncoder:
    """
    FIX C improvements over v2:
    - Larger vocab (400) and wider random projection (64-d)
    - All required slot flags (not just first 5)
    - Per-slot TF-IDF weight signals
    - 4-dim scenario fingerprint from hashing scenario-specific slot names
    - Extra struct features: apology count, tool_query count
    Projection matrix is still a fixed instance variable seeded once.
    """

    def __init__(self):
        self.vocab   = {}
        self.idf     = {}
        self.fitted  = False
        rng = np.random.RandomState(42)
        self._proj = rng.randn(VOCAB_SIZE, UTTERANCE_DIM).astype(np.float32)
        self._proj /= np.linalg.norm(self._proj, axis=0, keepdims=True) + 1e-8

    def fit(self, all_states: list):
        doc_freq = defaultdict(int)
        all_docs = []
        for s in all_states:
            words = self._tokenize(" ".join(s.get("utterances", [])))
            all_docs.append(words)
            for w in set(words):
                doc_freq[w] += 1
        sorted_words = sorted(doc_freq.items(), key=lambda x: -x[1])[:VOCAB_SIZE]
        self.vocab = {w: i for i, (w, _) in enumerate(sorted_words)}
        n_docs = len(all_docs) + 1
        self.idf = {w: math.log(n_docs / (doc_freq[w] + 1)) for w in self.vocab}
        self.fitted = True

    def encode(self, state: dict, last_action: str = None,
               consecutive_repeat: int = 0,
               ep_action_counts: dict = None) -> np.ndarray:
        if ep_action_counts is None:
            ep_action_counts = {}

        text  = " ".join(state.get("utterances", []))
        words = self._tokenize(text)
        tfidf_vec   = np.zeros(VOCAB_SIZE, dtype=np.float32)
        word_counts = defaultdict(int)
        for w in words:
            word_counts[w] += 1
        n_words = max(len(words), 1)
        for w, cnt in word_counts.items():
            if w in self.vocab:
                tfidf_vec[self.vocab[w]] = (cnt / n_words) * self.idf.get(w, 1.0)
        utt_feat = tfidf_vec @ self._proj  # (UTTERANCE_DIM,)

        intent    = state["dst"]["intent"]
        sentiment = state["sentiment"]
        slots     = state["dst"]["slots"]
        turn      = state["turn_count"]

        intent_vec = np.zeros(len(ISSUE_TYPES), dtype=np.float32)
        if intent in ISSUE_TO_IDX:
            intent_vec[ISSUE_TO_IDX[intent]] = 1.0

        sent_vec = np.zeros(len(SENTIMENTS), dtype=np.float32)
        if sentiment in SENT_TO_IDX:
            sent_vec[SENT_TO_IDX[sentiment]] = 1.0

        required  = REQUIRED_SLOTS.get(intent, [])
        fill_ratio = len([k for k in required if k in slots]) / max(len(required), 1)
        apol_count = min(ep_action_counts.get("apologize", 0) / 3.0, 1.0)
        tool_count = min(ep_action_counts.get("tool_query", 0) / 3.0, 1.0)

        struct_base = np.array([
            fill_ratio,
            min(turn / MAX_TURNS, 1.0),
            float(sentiment in ("angry", "very_angry")),
            float(fill_ratio >= 1.0),
            apol_count,    # FIX C: apology count in state
            tool_count,    # FIX C: tool_query count in state
        ], dtype=np.float32)  # 6 dims

        last_a_vec = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if last_action is not None and last_action in ACTION_TO_IDX:
            last_a_vec[ACTION_TO_IDX[last_action]] = 1.0

        repeat_feat = np.array([min(consecutive_repeat / 5.0, 1.0)], dtype=np.float32)

        # FIX C: all MAX_SLOTS slot presence flags
        slot_flags = np.zeros(MAX_SLOTS, dtype=np.float32)
        for i, slot_name in enumerate(required[:MAX_SLOTS]):
            slot_flags[i] = float(slot_name in slots)

        # FIX C: per-slot TF-IDF signal — how strongly each slot name appears in utterances
        slot_tfidf = np.zeros(MAX_SLOTS, dtype=np.float32)
        for i, slot_name in enumerate(required[:MAX_SLOTS]):
            slot_key = slot_name.replace("_", " ")
            slot_words = self._tokenize(slot_key)
            score = sum(tfidf_vec[self.vocab[w]] for w in slot_words if w in self.vocab)
            slot_tfidf[i] = min(score, 1.0)

        # FIX C: 4-dim scenario fingerprint — hashes the sorted slot names
        # so agent can distinguish e.g. tech_001 vs tech_051 based on slot vocabulary
        slot_hash = abs(hash(tuple(sorted(slots.keys())))) % (2 ** 32)
        fp = np.array([
            float((slot_hash >> 0)  & 0xFF) / 255.0,
            float((slot_hash >> 8)  & 0xFF) / 255.0,
            float((slot_hash >> 16) & 0xFF) / 255.0,
            float((slot_hash >> 24) & 0xFF) / 255.0,
        ], dtype=np.float32)

        full = np.concatenate([
            utt_feat, intent_vec, sent_vec,
            struct_base, last_a_vec, repeat_feat,
            slot_flags, slot_tfidf, fp
        ])
        assert len(full) == STATE_DIM, f"State dim mismatch: {len(full)} vs {STATE_DIM}"
        return full.astype(np.float32)

    def _tokenize(self, text: str) -> list:
        return text.lower().replace(":", " ").replace(",", " ").split()

    def get_state_dim(self) -> int:
        return STATE_DIM


# ─────────────────────────────────────────────────────────────────────────────
# 4. ACTOR-CRITIC NETWORK
# ─────────────────────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, num_actions: int = NUM_ACTIONS,
                 hidden: int = HIDDEN_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden),    nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.actor_head  = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, num_actions)
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1)
        )
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                gain = 0.01 if name in ("actor_head.2", "critic_head.2") else math.sqrt(2)
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        features = self.trunk(x)
        return self.actor_head(features), self.critic_head(features).squeeze(-1)

    def get_action(self, state_vec: np.ndarray, deterministic: bool = False,
                   mask: np.ndarray = None):
        x = torch.FloatTensor(state_vec).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.forward(x)

        if mask is not None:
            mask_t = torch.BoolTensor(mask).unsqueeze(0)
            logits = logits.masked_fill(~mask_t, float("-inf"))
            if not torch.isfinite(logits).any():
                logits = torch.zeros_like(logits)

        logits = torch.clamp(logits, min=-20.0, max=20.0)
        dist   = Categorical(logits=logits)
        action_idx = logits.argmax(dim=-1).item() if deterministic else dist.sample().item()
        log_prob   = dist.log_prob(torch.tensor(action_idx)).item()
        return action_idx, log_prob, value.item()

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor):
        logits, values = self.forward(states)
        if torch.isnan(logits).any():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
        logits = torch.clamp(logits, min=-20.0, max=20.0)
        dist   = Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()


# ─────────────────────────────────────────────────────────────────────────────
# 5. PPO MEMORY BUFFER
# ─────────────────────────────────────────────────────────────────────────────

class PPOMemory:
    def __init__(self):
        self.states    = []
        self.actions   = []
        self.log_probs = []
        self.rewards   = []
        self.values    = []
        self.dones     = []

    def store(self, state_vec, action_idx, log_prob, reward, value, done):
        self.states.append(state_vec)
        self.actions.append(action_idx)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns_and_advantages(self, last_value: float = 0.0):
        n          = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae        = 0.0
        for t in reversed(range(n)):
            next_val = self.values[t + 1] if t < n - 1 else last_value
            not_done = 1.0 - float(self.dones[t])
            delta    = self.rewards[t] + GAMMA * next_val * not_done - self.values[t]
            gae      = delta + GAMMA * GAE_LAMBDA * not_done * gae
            advantages[t] = gae
        returns = advantages + np.array(self.values, dtype=np.float32)
        return returns, advantages

    def get_tensors(self, returns, advantages):
        states_t     = torch.FloatTensor(np.array(self.states))
        actions_t    = torch.LongTensor(self.actions)
        old_lp_t     = torch.FloatTensor(self.log_probs)
        returns_t    = torch.FloatTensor(returns)
        advantages_t = torch.FloatTensor(advantages)

        if len(advantages) > 1:
            adv_std = advantages_t.std()
            if adv_std > 1e-8:
                advantages_t = (advantages_t - advantages_t.mean()) / (adv_std + 1e-8)
            else:
                advantages_t = advantages_t - advantages_t.mean()

        old_lp_t = torch.clamp(old_lp_t, min=-20.0, max=0.0)
        return states_t, actions_t, old_lp_t, returns_t, advantages_t

    def clear(self):
        self.__init__()


# ─────────────────────────────────────────────────────────────────────────────
# 6. PPO TRAINER  (FIX B: LR scheduling + FIX E: Huber value loss)
# ─────────────────────────────────────────────────────────────────────────────

class PPOTrainer:
    def __init__(self, model: ActorCritic, total_episodes: int = NUM_EPISODES):
        self.model          = model
        self.optimizer      = optim.Adam(model.parameters(), lr=LR, eps=1e-5)
        self.losses         = []
        self.total_episodes = total_episodes
        self.current_ep     = 0

    def _entropy_coef(self) -> float:
        frac = min(self.current_ep / max(self.total_episodes, 1), 1.0)
        return ENTROPY_COEF_START + frac * (ENTROPY_COEF_END - ENTROPY_COEF_START)

    def _update_lr(self):
        """FIX B: cosine LR decay from LR_WARMDOWN_START to end of training."""
        if self.current_ep < LR_WARMDOWN_START:
            lr = LR
        else:
            progress = (self.current_ep - LR_WARMDOWN_START) / max(
                self.total_episodes - LR_WARMDOWN_START, 1)
            # cosine decay
            lr = LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def update(self, memory: PPOMemory):
        if len(memory.states) < 2:
            return 0.0

        self._update_lr()   # FIX B
        returns, advantages = memory.compute_returns_and_advantages()
        states_t, actions_t, old_lp_t, returns_t, advantages_t = \
            memory.get_tensors(returns, advantages)

        n           = len(memory.states)
        total_loss  = 0.0
        num_updates = 0
        ent_coef    = self._entropy_coef()

        for _ in range(EPOCHS_PER_UPDATE):
            indices = np.random.permutation(n)
            for start in range(0, n, BATCH_SIZE):
                idx = indices[start:start + BATCH_SIZE]
                if len(idx) < 2:
                    continue

                new_lp, values, entropy = self.model.evaluate(states_t[idx], actions_t[idx])
                new_lp = torch.clamp(new_lp, min=-20.0, max=0.0)
                ratio  = torch.exp(new_lp - old_lp_t[idx])
                surr1  = ratio * advantages_t[idx]
                surr2  = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages_t[idx]

                # FIX E: Huber loss instead of MSE — less sensitive to reward outliers
                value_loss = F.huber_loss(values, returns_t[idx], delta=1.0)
                loss = (-torch.min(surr1, surr2).mean()
                        + VALUE_COEF  * value_loss
                        - ent_coef    * entropy.mean())

                if torch.isnan(loss) or torch.isinf(loss):
                    print("WARNING: NaN/Inf loss — skipping batch.")
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
                total_loss  += loss.item()
                num_updates += 1

        avg_loss = total_loss / max(num_updates, 1)
        self.losses.append(avg_loss)
        return avg_loss


# ─────────────────────────────────────────────────────────────────────────────
# ACTION MASK  (FIX A: sentiment-gated resolve)
# ─────────────────────────────────────────────────────────────────────────────

def build_action_mask(state: dict, ep_action_counts: dict) -> np.ndarray:
    """
    FIX A: resolve is now blocked when:
      - slots not filled (unchanged), OR
      - issue requires apologize-first AND agent hasn't apologized (turns 1-4), OR
      - sentiment is angry/very_angry AND apology count < 2 AND turn <= 5
        (this is the new gate that prevents bill_001-style failures)
    """
    mask      = np.ones(NUM_ACTIONS, dtype=bool)
    turn      = state["turn_count"]
    intent    = state["dst"]["intent"]
    slots     = state["dst"]["slots"]
    sentiment = state["sentiment"]
    required  = set(REQUIRED_SLOTS.get(intent, []))
    slots_filled   = required.issubset(set(slots.keys()))
    has_apologized = ep_action_counts.get("apologize", 0) > 0
    apol_count     = ep_action_counts.get("apologize", 0)

    if turn > 1:
        mask[ACTION_TO_IDX["greet"]] = False

    if turn < 3:
        mask[ACTION_TO_IDX["end_chat"]] = False

    if not slots_filled:
        mask[ACTION_TO_IDX["resolve"]] = False

    # Block resolve for issues that should be escalated when angry
    if (slots_filled
            and intent in ESCALATE_IF_ANGRY
            and sentiment in ("angry", "very_angry")):
        mask[ACTION_TO_IDX["resolve"]] = False

    # Apologize-first constraint (sensitive issue types, turns 1-4)
    if (slots_filled
            and intent in APOLOGIZE_BEFORE_RESOLVE
            and not has_apologized
            and turn <= 4):
        mask[ACTION_TO_IDX["resolve"]] = False

    # FIX A (v5): sentiment gate — very_angry needs 2 apologies, angry needs 1
    # Relaxed from v4 (which required 2 for both) to match actual data de-escalation paths
    if (slots_filled
            and sentiment == "very_angry"
            and apol_count < 2
            and turn <= 5):
        mask[ACTION_TO_IDX["resolve"]] = False

    if (slots_filled
            and sentiment == "angry"
            and apol_count < 1
            and turn <= 4):
        mask[ACTION_TO_IDX["resolve"]] = False

    for action, count in ep_action_counts.items():
        if count >= 4 and action in ACTION_TO_IDX:
            mask[ACTION_TO_IDX[action]] = False

    if not mask.any():
        mask[:] = True

    return mask


# ─────────────────────────────────────────────────────────────────────────────
# 7. EXPLORATION BONUS for rarely-used actions  (FIX F)
# ─────────────────────────────────────────────────────────────────────────────

def maybe_inject_exploration(action_counts: dict, total_acts: int,
                              state_vec: np.ndarray, model: ActorCritic,
                              mask: np.ndarray) -> tuple:
    """
    FIX F: if an action's global usage is below 1%, randomly force it
    with p=0.03 to keep the action alive in the policy.
    Returns (action_idx, log_prob, value) — may override model's choice.
    """
    rare_actions = []
    for a_idx, a in enumerate(ACTIONS):
        if mask[a_idx]:
            usage = action_counts.get(a, 0) / max(total_acts, 1)
            if usage < 0.01:
                rare_actions.append(a_idx)

    if rare_actions and random.random() < 0.03:
        action_idx = random.choice(rare_actions)
        x = torch.FloatTensor(state_vec).unsqueeze(0)
        with torch.no_grad():
            logits, value = model.forward(x)
        logits = torch.clamp(logits, min=-20.0, max=20.0)
        dist   = Categorical(logits=logits)
        log_prob = dist.log_prob(torch.tensor(action_idx)).item()
        return action_idx, log_prob, value.item()
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(data_path: str, num_episodes: int = NUM_EPISODES, verbose: bool = True,
          plots_dir: str = "plots"):
    print("=" * 60)
    print("RL CUSTOMER SUPPORT AGENT — v3 (All Issues Fixed)")
    print("=" * 60)

    env     = CustomerSupportEnv(data_path)
    encoder = StateEncoder()
    encoder.fit([s["initial_state"] for s in env._train_scenarios])
    state_dim = encoder.get_state_dim()

    print(f"State dimension   : {state_dim}")
    print(f"Action space      : {NUM_ACTIONS} actions")
    print(f"Train scenarios   : {len(env._train_scenarios)}")
    print(f"Holdout scenarios : {len(env._holdout_scenarios)}")
    print(f"Issue types       : {len(env._train_groups)} types")
    print(f"Training episodes : {num_episodes}")
    print(f"LR schedule       : {LR} → cosine → {LR_MIN} from ep {LR_WARMDOWN_START}")
    print("-" * 60)

    model   = ActorCritic(state_dim=state_dim)
    trainer = PPOTrainer(model, total_episodes=num_episodes)
    memory  = PPOMemory()

    episode_rewards = deque(maxlen=100)
    episode_lengths = deque(maxlen=100)
    success_rates   = deque(maxlen=100)
    action_counts   = defaultdict(int)
    total_acts      = 0

    best_avg_reward  = -float("inf")
    best_model_state = None

    log_episodes      = []
    log_avg_rewards   = []
    log_avg_lengths   = []
    log_success_rates = []
    log_losses        = []
    log_holdout_sr    = []    # FIX D: track holdout success rate

    CURRICULUM_EPISODES = 700

    for episode in range(1, num_episodes + 1):
        trainer.current_ep = episode
        curriculum_phase   = 0 if episode <= CURRICULUM_EPISODES else 1
        state              = env.reset(curriculum_phase=curriculum_phase)
        intent             = state["dst"]["intent"]
        req                = REQUIRED_SLOTS.get(intent, [])

        ep_action_counts = defaultdict(int)
        last_action      = None
        consecutive_rep  = 0
        prev_slot_fill   = 0.0
        ep_apologized    = False

        state_vec = encoder.encode(state, last_action=None, consecutive_repeat=0,
                                   ep_action_counts=ep_action_counts)
        done      = False
        ep_reward = 0.0
        ep_length = 0
        ep_actions = []

        while not done and ep_length < MAX_TURNS:
            mask = build_action_mask(state, ep_action_counts)

            # FIX F: exploration injection for rarely-used actions
            expl = maybe_inject_exploration(
                action_counts, total_acts, state_vec, model, mask)
            if expl is not None:
                action_idx, log_prob, value = expl
            else:
                action_idx, log_prob, value = model.get_action(state_vec, mask=mask)

            action = ACTIONS[action_idx]

            if action == last_action:
                consecutive_rep += 1
            else:
                consecutive_rep = 0
            ep_action_counts[action] += 1
            if action == "apologize":
                ep_apologized = True

            slots_now      = state["dst"]["slots"]
            prev_slot_fill = len([k for k in req if k in slots_now]) / max(len(req), 1)

            next_state, reward, done, info = env.step(
                action, ep_action_counts, prev_slot_fill, ep_apologized)
            next_state_vec = encoder.encode(next_state, last_action=action,
                                            consecutive_repeat=consecutive_rep,
                                            ep_action_counts=ep_action_counts)

            memory.store(state_vec, action_idx, log_prob, reward, value, done)

            last_action = action
            state_vec   = next_state_vec
            state       = next_state
            ep_reward  += reward
            ep_length  += 1
            ep_actions.append(action)
            action_counts[action] += 1
            total_acts += 1

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_length)

        final_sent = state.get("sentiment", "")
        last_act   = ep_actions[-1] if ep_actions else ""
        success = (final_sent == "satisfied") or \
                  (last_act == "escalate" and env.scenario.get("issue_type") in MUST_ESCALATE) or \
                  (last_act == "escalate" and env.scenario.get("issue_type") in ESCALATE_IF_ANGRY
                   and env.scenario.get("initial_state", {}).get("sentiment") in ("angry", "very_angry")) or \
                  (last_act == "resolve"  and final_sent in ("satisfied", "neutral"))
        success_rates.append(float(success))

        trainer.update(memory)
        memory.clear()

        if episode % EVAL_EVERY == 0:
            avg_r    = np.mean(episode_rewards)
            avg_len  = np.mean(episode_lengths)
            avg_suc  = np.mean(success_rates) * 100
            avg_loss = np.mean(trainer.losses[-EVAL_EVERY:]) if trainer.losses else 0.0

            # FIX D: quick holdout success rate check every EVAL_EVERY episodes
            hold_sr = _quick_holdout_eval(model, encoder, env, n=30)

            log_episodes.append(episode)
            log_avg_rewards.append(avg_r)
            log_avg_lengths.append(avg_len)
            log_success_rates.append(avg_suc)
            log_losses.append(avg_loss)
            log_holdout_sr.append(hold_sr)

            if avg_r > best_avg_reward:
                best_avg_reward  = avg_r
                best_model_state = copy.deepcopy(model.state_dict())

            if verbose:
                phase = "[curriculum]" if episode <= CURRICULUM_EPISODES else "[full]    "
                lr_now = trainer.optimizer.param_groups[0]["lr"]
                print(f"Ep {episode:5d}/{num_episodes} | "
                      f"Rew: {avg_r:+.3f} | "
                      f"Len: {avg_len:.1f} | "
                      f"Suc: {avg_suc:.1f}% | "
                      f"Hold: {hold_sr:.1f}% | "
                      f"Loss: {avg_loss:.4f} | "
                      f"LR: {lr_now:.2e} | "
                      f"Ent: {trainer._entropy_coef():.4f} {phase}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"Best Average Reward: {best_avg_reward:+.3f}")
    print("=" * 60)
    print(f"\nAction Distribution (all {num_episodes} episodes):")
    for a in ACTIONS:
        pct = action_counts[a] / max(total_acts, 1) * 100
        bar = "█" * int(pct / 2)
        print(f"  {a:20s} {pct:5.1f}% {bar}")

    if best_model_state:
        model.load_state_dict(best_model_state)

    os.makedirs(plots_dir, exist_ok=True)
    plot_training_curves(
        log_episodes, log_avg_rewards, log_success_rates,
        log_avg_lengths, log_losses, action_counts,
        log_holdout_sr=log_holdout_sr,
        save_path=os.path.join(plots_dir, "training_curves.png")
    )
    return model, encoder, env


def _quick_holdout_eval(model: ActorCritic, encoder: StateEncoder,
                         env: CustomerSupportEnv, n: int = 30) -> float:
    """FIX D: lightweight holdout check during training loop."""
    model.eval()
    successes = []
    for _ in range(n):
        state = env.reset(use_holdout=True)
        issue_type = env.scenario.get("issue_type", "unknown")
        intent     = state["dst"]["intent"]
        req        = REQUIRED_SLOTS.get(intent, [])
        done       = False
        ep_len     = 0
        last_act   = None
        last_sent  = state["sentiment"]
        last_action     = None
        consec_rep      = 0
        prev_slot_fill  = 0.0
        ep_action_counts = defaultdict(int)
        ep_apologized    = False

        while not done and ep_len < MAX_TURNS:
            sv   = encoder.encode(state, last_action=last_action,
                                   consecutive_repeat=consec_rep,
                                   ep_action_counts=ep_action_counts)
            mask = build_action_mask(state, ep_action_counts)
            action_idx, _, _ = model.get_action(sv, deterministic=True, mask=mask)
            action = ACTIONS[action_idx]
            if action == last_action:
                consec_rep += 1
            else:
                consec_rep = 0
            ep_action_counts[action] += 1
            if action == "apologize":
                ep_apologized = True
            slots_now      = state["dst"]["slots"]
            prev_slot_fill = len([k for k in req if k in slots_now]) / max(len(req), 1)
            next_state, _, done, _ = env.step(
                action, ep_action_counts, prev_slot_fill, ep_apologized)
            ep_len     += 1
            last_act    = action
            last_sent   = next_state["sentiment"]
            last_action = action
            state       = next_state

        success = (last_sent == "satisfied") or \
                  (last_act == "resolve"  and last_sent in ("satisfied", "neutral")) or \
                  (last_act == "escalate" and (issue_type in MUST_ESCALATE or issue_type in ESCALATE_IF_ANGRY))
        successes.append(float(success))

    model.train()
    return float(np.mean(successes)) * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# 9. DEMO / INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_demo_episode(model: ActorCritic, encoder: StateEncoder,
                     env: CustomerSupportEnv,
                     scenario_id: str = None, plots_dir: str = "plots"):
    # Search both train and holdout pools
    all_scenarios = env._train_scenarios + env._holdout_scenarios
    if scenario_id:
        matching = [s for s in all_scenarios if s.get("scenario_id") == scenario_id]
        if matching:
            env.scenario        = matching[0]
            env.state           = copy.deepcopy(matching[0]["initial_state"])
            env.episode_history = []
            state               = copy.deepcopy(env.state)
        else:
            print(f"  [demo] '{scenario_id}' not found — using random scenario.")
            state = env.reset()
    else:
        state = env.reset()

    intent = state["dst"]["intent"]
    req    = REQUIRED_SLOTS.get(intent, [])

    print("\n" + "─" * 60)
    print(f"DEMO | Scenario: {env.scenario.get('scenario_id','?')} | "
          f"Issue: {env.scenario.get('issue_type','?')} | "
          f"Sentiment: {state['sentiment']}")
    print("─" * 60)
    print(f"Customer: {state['utterances'][0]}")

    total_reward     = 0.0
    done             = False
    turns            = 0
    last_action      = None
    consecutive_rep  = 0
    prev_slot_fill   = 0.0
    ep_action_counts = defaultdict(int)
    ep_apologized    = False

    demo_turns   = []
    demo_rewards = []
    demo_actions = []
    demo_sents   = []

    while not done and turns < MAX_TURNS:
        state_vec  = encoder.encode(state, last_action=last_action,
                                    consecutive_repeat=consecutive_rep,
                                    ep_action_counts=ep_action_counts)
        mask       = build_action_mask(state, ep_action_counts)
        action_idx, _, _ = model.get_action(state_vec, deterministic=True, mask=mask)
        action     = ACTIONS[action_idx]

        if action == last_action:
            consecutive_rep += 1
        else:
            consecutive_rep = 0
        ep_action_counts[action] += 1
        if action == "apologize":
            ep_apologized = True

        slots_now      = state["dst"]["slots"]
        prev_slot_fill = len([k for k in req if k in slots_now]) / max(len(req), 1)

        next_state, reward, done, info = env.step(
            action, ep_action_counts, prev_slot_fill, ep_apologized)

        print(f"\n[Turn {state['turn_count']}] Agent: {action.upper()} (reward={reward:+.2f})")
        if info["customer_reply"]:
            print(f"Customer: {info['customer_reply']}")
        print(f"Sentiment: {state['sentiment']} → {next_state['sentiment']}")
        print(f"Slots filled: {list(next_state['dst']['slots'].keys())}")

        demo_turns.append(state["turn_count"])
        demo_rewards.append(reward)
        demo_actions.append(action)
        demo_sents.append(next_state["sentiment"])

        last_action   = action
        total_reward += reward
        state         = next_state
        turns        += 1

    status = "DONE" if done else "MAX TURNS"
    print(f"\n{status} | Total Reward: {total_reward:+.3f} | "
          f"Final Sentiment: {state['sentiment']}")
    print("─" * 60)

    os.makedirs(plots_dir, exist_ok=True)
    sid = env.scenario.get("scenario_id", "demo")
    plot_demo_episode(sid, demo_turns, demo_rewards, demo_actions, demo_sents,
                      total_reward, state["sentiment"],
                      save_path=os.path.join(plots_dir, f"demo_{sid}.png"))
    return total_reward


# ─────────────────────────────────────────────────────────────────────────────
# 10. SAVE / LOAD
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model: ActorCritic, encoder: StateEncoder,
               path: str = "trained_agent.pt"):
    torch.save({
        "model_state": model.state_dict(),
        "state_dim":   encoder.get_state_dim(),
        "vocab":       encoder.vocab,
        "idf":         encoder.idf,
    }, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    checkpoint = torch.load(path, weights_only=True)
    model      = ActorCritic(state_dim=checkpoint["state_dim"])
    model.load_state_dict(checkpoint["model_state"])
    encoder        = StateEncoder()
    encoder.vocab  = checkpoint["vocab"]
    encoder.idf    = checkpoint["idf"]
    encoder.fitted = True
    print(f"Model loaded ← {path}")
    return model, encoder


# ─────────────────────────────────────────────────────────────────────────────
# 11. EVALUATION  (FIX D: separate train-set and holdout metrics)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model: ActorCritic, encoder: StateEncoder,
             env: CustomerSupportEnv, n_eval: int = 200):
    """Evaluate on both training scenarios and held-out scenarios."""
    model.eval()

    def _run_eval(use_holdout: bool, n: int):
        rewards       = []
        lengths       = []
        successes     = []
        issue_results = defaultdict(list)
        for _ in range(n):
            state      = env.reset(curriculum_phase=1, use_holdout=use_holdout)
            issue_type = env.scenario.get("issue_type", "unknown")
            intent     = state["dst"]["intent"]
            req        = REQUIRED_SLOTS.get(intent, [])
            done       = False
            ep_r       = 0.0
            ep_len     = 0
            last_act   = None
            last_sent  = state["sentiment"]
            last_action      = None
            consec_rep       = 0
            prev_slot_fill   = 0.0
            ep_action_counts = defaultdict(int)
            ep_apologized    = False

            while not done and ep_len < MAX_TURNS:
                sv   = encoder.encode(state, last_action=last_action,
                                       consecutive_repeat=consec_rep,
                                       ep_action_counts=ep_action_counts)
                mask = build_action_mask(state, ep_action_counts)
                action_idx, _, _ = model.get_action(sv, deterministic=True, mask=mask)
                action = ACTIONS[action_idx]
                if action == last_action:
                    consec_rep += 1
                else:
                    consec_rep = 0
                ep_action_counts[action] += 1
                if action == "apologize":
                    ep_apologized = True
                slots_now      = state["dst"]["slots"]
                prev_slot_fill = len([k for k in req if k in slots_now]) / max(len(req), 1)
                next_state, reward, done, _ = env.step(
                    action, ep_action_counts, prev_slot_fill, ep_apologized)
                ep_r       += reward
                ep_len     += 1
                last_act    = action
                last_sent   = next_state["sentiment"]
                last_action = action
                state       = next_state

            success = (last_sent == "satisfied") or \
                      (last_act == "resolve"  and last_sent in ("satisfied", "neutral")) or \
                      (last_act == "escalate" and (issue_type in MUST_ESCALATE or issue_type in ESCALATE_IF_ANGRY))
            rewards.append(ep_r)
            lengths.append(ep_len)
            successes.append(float(success))
            issue_results[issue_type].append(float(success))
        return rewards, lengths, successes, issue_results

    for label, use_holdout in [("TRAIN SET", False), ("HOLDOUT SET", True)]:
        n = n_eval if not use_holdout else min(n_eval, len(env._holdout_scenarios))
        rewards, lengths, successes, issue_results = _run_eval(use_holdout, n)
        print("\n" + "=" * 60)
        print(f"EVALUATION — {label}")
        print("=" * 60)
        print(f"Avg Reward:      {np.mean(rewards):+.3f} ± {np.std(rewards):.3f}")
        print(f"Avg Length:      {np.mean(lengths):.2f} turns")
        print(f"Overall Success: {np.mean(successes)*100:.1f}%")
        print("\nSuccess Rate by Issue Type:")
        for issue, results in sorted(issue_results.items()):
            bar = "█" * int(np.mean(results) * 20)
            print(f"  {issue:30s} {np.mean(results)*100:5.0f}%  n={len(results):3d}  {bar}")
        print("=" * 60)

    model.train()


# ─────────────────────────────────────────────────────────────────────────────
# 12. PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

_C = {
    "bg": "#0f1117", "panel": "#1a1d27", "grid": "#2a2d3a",
    "accent": "#4f8ef7", "green": "#3ecf8e", "orange": "#f5a623",
    "red": "#e05c5c", "text": "#e0e4f0", "subtext": "#8892aa",
    "purple": "#a78bfa",
}
_ACTION_COLORS = ["#4f8ef7","#3ecf8e","#f5a623","#e05c5c","#a78bfa",
                  "#34d399","#fb923c","#60a5fa","#f472b6"]
_SENT_COLOR = {
    "neutral": "#8892aa", "frustrated": "#f5a623",
    "angry": "#e05c5c",   "very_angry": "#b91c1c", "satisfied": "#3ecf8e",
}


def _dark(fig, axes_flat):
    fig.patch.set_facecolor(_C["bg"])
    for ax in axes_flat:
        ax.set_facecolor(_C["panel"])
        ax.tick_params(colors=_C["subtext"], labelsize=8)
        ax.xaxis.label.set_color(_C["text"])
        ax.yaxis.label.set_color(_C["text"])
        ax.title.set_color(_C["text"])
        for spine in ax.spines.values():
            spine.set_color(_C["grid"])
        ax.grid(color=_C["grid"], linewidth=0.6, linestyle="--", alpha=0.7)


def plot_training_curves(episodes, avg_rewards, success_rates,
                         avg_lengths, losses, action_counts,
                         log_holdout_sr=None,
                         save_path: str = "plots/training_curves.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("PPO Customer Support Agent v3 — Training Dashboard",
                 color=_C["text"], fontsize=13, fontweight="bold", y=0.98)
    _dark(fig, axes.flat)
    ep = np.array(episodes)

    ax = axes[0, 0]
    ax.plot(ep, avg_rewards, color=_C["accent"], linewidth=1.8, label="Avg Reward (100 ep)")
    ax.axhline(0, color=_C["grid"], linewidth=0.8, linestyle=":")
    ax.fill_between(ep, avg_rewards, 0,
                    where=np.array(avg_rewards) >= 0, alpha=0.15, color=_C["green"])
    ax.fill_between(ep, avg_rewards, 0,
                    where=np.array(avg_rewards) < 0,  alpha=0.15, color=_C["red"])
    ax.set_title("Average Reward"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
    ax.legend(fontsize=7, labelcolor=_C["subtext"],
              facecolor=_C["panel"], edgecolor=_C["grid"])

    ax = axes[0, 1]
    ax.plot(ep, success_rates, color=_C["green"], linewidth=1.8, label="Train Success %")
    if log_holdout_sr:
        ax.plot(ep, log_holdout_sr, color=_C["purple"], linewidth=1.4,
                linestyle="--", label="Holdout Success %")
    ax.set_ylim(0, 105)
    ax.axhline(50, color=_C["grid"], linewidth=0.8, linestyle=":")
    ax.axhline(80, color=_C["orange"], linewidth=0.8, linestyle=":", alpha=0.6)
    ax.fill_between(ep, success_rates, alpha=0.1, color=_C["green"])
    ax.set_title("Success Rate (Train vs Holdout)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Success %")
    ax.legend(fontsize=7, labelcolor=_C["subtext"],
              facecolor=_C["panel"], edgecolor=_C["grid"])

    ax  = axes[1, 0]
    ax2 = ax.twinx()
    ax.plot(ep, avg_lengths, color=_C["orange"], linewidth=1.8, label="Avg Length")
    ax2.plot(ep, losses, color=_C["red"], linewidth=1.2,
             linestyle="--", alpha=0.8, label="PPO Loss")
    ax.set_title("Episode Length & PPO Loss"); ax.set_xlabel("Episode")
    ax.set_ylabel("Turns", color=_C["orange"]); ax2.set_ylabel("Loss", color=_C["red"])
    ax.tick_params(axis="y", colors=_C["orange"])
    ax2.tick_params(axis="y", colors=_C["red"])
    ax2.spines["right"].set_color(_C["grid"]); ax2.set_facecolor(_C["panel"])
    l1, b1 = ax.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
    ax.legend(l1+l2, b1+b2, fontsize=7, labelcolor=_C["subtext"],
              facecolor=_C["panel"], edgecolor=_C["grid"])

    ax = axes[1, 1]
    total = sum(action_counts.values())
    sorted_actions = sorted(ACTIONS, key=lambda a: action_counts.get(a, 0), reverse=True)
    pcts   = [action_counts.get(a, 0) / max(total, 1) * 100 for a in sorted_actions]
    colors = [_ACTION_COLORS[i % len(_ACTION_COLORS)] for i in range(len(sorted_actions))]
    bars   = ax.barh(sorted_actions, pcts, color=colors, height=0.65)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", ha="left",
                color=_C["subtext"], fontsize=7)
    ax.set_title("Action Distribution"); ax.set_xlabel("Usage %")
    ax.set_xlim(0, max(pcts) * 1.2 + 2); ax.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=130, bbox_inches="tight",
                facecolor=_C["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Training curves saved → {save_path}")


def plot_demo_episode(scenario_id, turns, rewards, actions, sentiments,
                      total_reward, final_sentiment,
                      save_path: str = "plots/demo_episode.png"):
    if not turns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    title = (f"Demo — {scenario_id}  |  Total Reward: {total_reward:+.2f}"
             f"  |  Final Sentiment: {final_sentiment}")
    fig.suptitle(title, color=_C["text"], fontsize=10, fontweight="bold")
    _dark(fig, axes.flat)
    xs = np.arange(len(turns))

    ax = axes[0]
    bar_colors = [_C["green"] if r >= 0 else _C["red"] for r in rewards]
    bars = ax.bar(xs, rewards, color=bar_colors, width=0.6)
    ax.axhline(0, color=_C["grid"], linewidth=0.8)
    for i, (bar, act) in enumerate(zip(bars, actions)):
        yoff = 0.05 if rewards[i] >= 0 else -0.12
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + yoff,
                act.replace("_", "\n"), ha="center", va="bottom",
                fontsize=6, color=_C["subtext"])
    ax.set_xticks(xs); ax.set_xticklabels([f"T{t}" for t in turns], fontsize=8)
    ax.set_title("Per-Turn Reward"); ax.set_ylabel("Reward"); ax.set_xlabel("Turn")

    ax = axes[1]
    cum = np.cumsum(rewards)
    ax.plot(xs, cum, color=_C["accent"], linewidth=2, marker="o", markersize=5)
    ax.fill_between(xs, cum, alpha=0.15, color=_C["accent"])
    for i, sent in enumerate(sentiments):
        ax.axvspan(i - 0.5, i + 0.5, ymin=0, ymax=0.05,
                   color=_SENT_COLOR.get(sent, _C["subtext"]), alpha=0.85)
    ax.set_xticks(xs); ax.set_xticklabels([f"T{t}" for t in turns], fontsize=8)
    ax.set_title("Cumulative Reward (strip = sentiment)")
    ax.set_ylabel("Cumulative Reward"); ax.set_xlabel("Turn")
    patches = [mpatches.Patch(color=c, label=s) for s, c in _SENT_COLOR.items()]
    ax.legend(handles=patches, fontsize=6, labelcolor=_C["subtext"],
              facecolor=_C["panel"], edgecolor=_C["grid"],
              loc="upper left", ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(save_path, dpi=130, bbox_inches="tight",
                facecolor=_C["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Demo plot saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 13. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    DATA_PATH = os.path.join(_PROJECT_ROOT, "data", "merged_scenarios.json")
    PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
    SAVE_PATH = os.path.join(os.path.dirname(__file__), "trained_agent.pt")

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: data file not found at {DATA_PATH}")
        print("Run scripts/merge_and_stats.py first to produce data/merged_scenarios.json")
        exit(1)

    os.makedirs(PLOTS_DIR, exist_ok=True)

    model, encoder, env = train(
        data_path=DATA_PATH,
        num_episodes=NUM_EPISODES,
        verbose=True,
        plots_dir=PLOTS_DIR,
    )

    evaluate(model, encoder, env, n_eval=200)

    print("\nRunning demo episodes...")
    demo_ids = ["del_001", "ship_001", "fraud_001", "bill_001", "tech_001",
                "delay_001", "ship_051", "tech_051", "bill_056", "delay_006"]
    for sid in demo_ids:
        run_demo_episode(model, encoder, env, scenario_id=sid, plots_dir=PLOTS_DIR)

    save_model(model, encoder, SAVE_PATH)
    print(f"\nAll plots → {PLOTS_DIR}/")
    print("Done.")
    print("\nTo reload the trained model:")
    print("  from rl_agent_v3 import load_model, run_demo_episode, CustomerSupportEnv")
    print("  model, encoder = load_model('trained_agent.pt')")