# voxgate — Entity Relationship Design

Storage is a single DuckDB file per project (`.voxgate/voxgate.duckdb`). Audio is stored on disk,
content-addressed by SHA-256 (`.voxgate/audio/ab/cd/<sha>.wav`). Definitions (suites, scenarios,
conditions, judges) are **immutable once hashed**: a change creates a new row with a new hash.

The schema splits into three groups:

- **Definitions**: what we test. Versioned and immutable.
- **Execution**: what happened. Append-only.
- **Results**: what we measured and decided. Recomputable from execution.

```mermaid
erDiagram
    SUITE ||--o{ SUITE_SCENARIO : contains
    SCENARIO ||--o{ SUITE_SCENARIO : "member of"
    SUITE ||--o{ SUITE_CONDITION : contains
    CHANNEL_CONDITION ||--o{ SUITE_CONDITION : "member of"
    SUITE }o--|| NORMALIZER : "scored with"
    SCENARIO }o--|| PERSONA : "caller is"
    SCENARIO ||--o{ CRITICAL_ENTITY : declares
    SCENARIO ||--o{ EXPECTED_TOOL_CALL : expects

    AGENT_CONFIG ||--o{ RUN : "evaluated in"
    SUITE ||--o{ RUN : "executed as"
    RUN ||--o{ TRIAL : has
    SCENARIO ||--o{ TRIAL : instantiates
    CHANNEL_CONDITION ||--o{ TRIAL : "under"
    TRIAL ||--o{ TURN : has
    TRIAL ||--o{ EVENT : "timeline"
    TURN ||--o{ EVENT : groups
    TURN ||--o{ TOOL_CALL : triggers
    TRIAL ||--|| WORLD_SNAPSHOT : "ends in"
    TURN }o--o| AUDIO_BLOB : "caller audio"
    TURN }o--o| AUDIO_BLOB : "agent audio"

    TRIAL ||--o{ METRIC_VALUE : scored
    TURN ||--o{ METRIC_VALUE : scored
    JUDGE ||--o{ METRIC_VALUE : produces
    TRIAL ||--o| ATTRIBUTION : "failure cause"
    TRIAL ||--o{ HUMAN_LABEL : labelled
    JUDGE ||--o{ CALIBRATION : "measured by"

    RUN ||--o{ COMPARISON : baseline
    RUN ||--o{ COMPARISON : candidate
    COMPARISON ||--o{ METRIC_COMPARISON : has
    COMPARISON ||--o| GATE_DECISION : yields

    SUITE {
        string suite_id PK "name@version"
        string name
        string version
        string content_hash "sha256 of scenarios+conditions+normalizer"
        string normalizer_id FK
        timestamp created_at
    }
    SCENARIO {
        string scenario_id PK
        string content_hash
        string persona_id FK
        string domain "e.g. voxgate.domains.reservations"
        string goal
        json   caller_facts
        json   caller_policy "scripted turns / llm persona spec"
        json   interruptions "scripted barge-ins"
        json   initial_world
        json   expected_state
        json   forbidden_state
        int    max_turns
        string difficulty_tag
    }
    PERSONA {
        string persona_id PK
        string speaking_style
        string tts_voice
        float  speaking_rate_wpm
        float  pause_profile_ms
    }
    CRITICAL_ENTITY {
        string entity_id PK
        string scenario_id FK
        string entity_type "date|time|number|money|name|id"
        string canonical_value
        json   surface_forms
    }
    EXPECTED_TOOL_CALL {
        string expected_call_id PK
        string scenario_id FK
        string tool_name
        json   expected_args "typed comparators per slot"
        bool   forbidden
        bool   required
    }
    CHANNEL_CONDITION {
        string condition_id PK
        string mode "text|simulated|audio"
        string noise_type
        float  snr_db "null = clean"
        string codec "pcm16k|mulaw8k"
        float  packet_loss
        float  sim_target_wer "simulated mode"
        float  sim_entity_error_mult
        json   timing_model "latency distributions"
    }
    NORMALIZER {
        string normalizer_id PK "name@version"
        string content_hash
    }
    AGENT_CONFIG {
        string agent_config_id PK
        string adapter "python|websocket"
        string name
        json   params "model, endpoint_ms, prompt hash..."
        string config_hash
        string git_sha
    }
    RUN {
        string run_id PK
        string suite_id FK
        string agent_config_id FK
        int    trials_per_cell
        int    base_seed
        string harness_version
        string clock_kind "simulated|wall"
        timestamp started_at
        timestamp finished_at
        string status
    }
    TRIAL {
        string trial_id PK
        string run_id FK
        string scenario_id FK
        string condition_id FK
        int    trial_index
        int    seed
        string end_reason "goal|max_turns|hangup|error|sim_invalid"
        bool   valid "false if caller sanity check failed"
        bool   task_success
        int    duration_ms
    }
    TURN {
        string turn_id PK
        string trial_id FK
        int    idx
        string speaker "caller|agent"
        string text_intended "ground truth (caller) / agent output"
        string text_heard "ASR output of caller turn"
        string audio_in_sha FK
        string audio_out_sha FK
        int    t_speech_start_ms
        int    t_speech_end_ms
        bool   was_interrupted
    }
    EVENT {
        string event_id PK
        string trial_id FK
        string turn_id FK
        string kind "user_speech_start|user_speech_end|agent_audio_start|agent_audio_end|barge_in|asr_final|llm_first_token|tts_first_byte|tool_call"
        int    t_ms "monotonic, trial-relative"
        json   payload
    }
    TOOL_CALL {
        string tool_call_id PK
        string turn_id FK
        string tool_name
        json   args
        json   result
        bool   side_effecting
        int    t_ms
    }
    WORLD_SNAPSHOT {
        string trial_id PK
        json   state_end
        json   diff_from_initial
    }
    AUDIO_BLOB {
        string sha256 PK
        string path
        int    sample_rate
        int    duration_ms
    }
    METRIC_VALUE {
        string metric_value_id PK
        string trial_id FK
        string turn_id FK "null for trial-level"
        string metric "task_success|wer|eer|v2v_ms|cut_in|barge_in_stop_ms|..."
        string metric_version
        string judge_id FK "null for exact metrics"
        float  value
        json   detail "e.g. WER alignment"
    }
    ATTRIBUTION {
        string trial_id PK
        string cause "asr|llm|flow|timing|sim_invalid|none"
        json   evidence "which entity, where it broke"
    }
    JUDGE {
        string judge_id PK
        string kind "rubric_llm"
        string model
        string prompt_hash
        bool   advisory "true if kappa below threshold"
    }
    HUMAN_LABEL {
        string label_id PK
        string trial_id FK
        string labeler
        string metric
        float  value
        timestamp labelled_at
    }
    CALIBRATION {
        string calibration_id PK
        string judge_id FK
        int    n_labels
        float  kappa
        float  kappa_ci_low
        float  kappa_ci_high
    }
    COMPARISON {
        string comparison_id PK
        string baseline_run_id FK
        string candidate_run_id FK
        int    bootstrap_b
        int    seed
        timestamp created_at
    }
    METRIC_COMPARISON {
        string comparison_id FK
        string metric
        string condition_id "null = pooled"
        float  baseline_value
        float  candidate_value
        float  delta
        float  ci_low
        float  ci_high
        float  p_value
        float  mde
        int    n_scenarios
    }
    GATE_DECISION {
        string comparison_id PK
        string gate_config_hash
        string verdict "pass|block|underpowered"
        json   reasons
    }
```

## Key design decisions

1. **`TURN.text_intended` vs `TURN.text_heard`.** This pair is the ground truth that makes WER, EER
   and attribution exact. The caller simulator writes `text_intended`; the channel and the agent's
   ASR produce `text_heard`. An LLM-judge harness doesn't have this column, and it's the main
   reason voxgate can be "measured, not judged".
2. **`EVENT` is the single source of timing truth.** Every timing metric is a query over events for
   one trial, on one monotonic clock. `RUN.clock_kind` records whether that clock was simulated or
   wall-clock, so the two are never compared by accident.
3. **Comparisons only pair on the same suite hash.** `compare` refuses runs whose `suite_id`
   differs. Paired, clustered statistics need the same scenarios, conditions and seeds.
4. **`TRIAL.valid`.** Trials where the simulated caller broke its own script are excluded from
   scoring, and the count is reported. Silently scoring them would blame the agent for simulator
   bugs.
5. **`METRIC_VALUE.judge_id` is null for exact metrics.** You can query "what share of our signal
   comes from a model judge?" The target is: only advisory metrics.
6. **Results are derived.** `METRIC_VALUE`, `ATTRIBUTION`, `METRIC_COMPARISON` and `GATE_DECISION`
   can be rebuilt from execution tables with a new metric version, without re-running calls.

## Cardinality sanity check (example suite)

40 scenarios × 4 channel conditions × 5 trials = **800 trials per run**. At about 8 turns per
trial, that's ~6,400 turns and ~40k events per run. Trivial for DuckDB; a full run's results are a
few MB, excluding audio.
