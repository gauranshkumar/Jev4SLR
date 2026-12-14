BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS jev_samples (
    sample_id TEXT PRIMARY KEY NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES Dataset(DatasetID),
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jev_sample_articles (
    sample_id TEXT NOT NULL REFERENCES jev_samples(sample_id),
    ordinal INTEGER NOT NULL CHECK (ordinal > 0),
    article_id TEXT NOT NULL REFERENCES Articles(Key),
    PRIMARY KEY (sample_id, ordinal),
    UNIQUE (sample_id, article_id)
);
CREATE TABLE IF NOT EXISTS jev_prompts (
    prompt_key INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES Dataset(DatasetID),
    prompt_id TEXT NOT NULL,
    original_file TEXT NOT NULL,
    original_text TEXT NOT NULL,
    original_sha256 TEXT NOT NULL,
    adapted_file TEXT NOT NULL,
    instructions TEXT NOT NULL,
    adapted_sha256 TEXT NOT NULL,
    UNIQUE (dataset_id, prompt_id)
);
CREATE TABLE IF NOT EXISTS jev_experiments (
    experiment_id TEXT PRIMARY KEY NOT NULL,
    sample_id TEXT NOT NULL REFERENCES jev_samples(sample_id),
    prompt_key INTEGER NOT NULL REFERENCES jev_prompts(prompt_key),
    model TEXT NOT NULL,
    primitive TEXT NOT NULL CHECK (primitive IN ('noul', 'choice')),
    threshold TEXT NOT NULL,
    timeout_seconds REAL NOT NULL CHECK (timeout_seconds > 0),
    max_attempts INTEGER NOT NULL CHECK (max_attempts > 0),
    input_sha256 TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    backend TEXT NOT NULL CHECK (backend IN ('openrouter', 'kev', 'mock')),
    choice_options INTEGER NOT NULL CHECK (choice_options IN (2, 4))
);
CREATE TABLE IF NOT EXISTS jev_attempts (
    experiment_id TEXT NOT NULL REFERENCES jev_experiments(experiment_id),
    article_id TEXT NOT NULL REFERENCES Articles(Key),
    attempt INTEGER NOT NULL CHECK (attempt > 0),
    timestamp_utc TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'error')),
    retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)),
    error_message TEXT,
    http_status INTEGER,
    model_returned TEXT,
    response_id TEXT,
    provider TEXT,
    native_noul TEXT,
    native_choice TEXT,
    native_confidence TEXT,
    probability_include TEXT,
    probability_exclude TEXT,
    probability_maybe_include TEXT,
    probability_maybe_exclude TEXT,
    predicted_decision TEXT CHECK (predicted_decision IN ('INCLUDE', 'EXCLUDE')),
    latency_ms REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd TEXT,
    request_json BLOB NOT NULL,
    response_json BLOB,
    CHECK ((status = 'ok') = (predicted_decision IS NOT NULL)),
    PRIMARY KEY (experiment_id, article_id, attempt)
);
CREATE UNIQUE INDEX IF NOT EXISTS jev_one_success
ON jev_attempts(experiment_id, article_id) WHERE status = 'ok';
COMMIT;
