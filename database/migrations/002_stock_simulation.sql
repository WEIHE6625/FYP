-- One independent, resumable historical simulation for this local application.
CREATE TABLE IF NOT EXISTS stock_simulation (
    simulation_id INTEGER PRIMARY KEY CHECK (simulation_id = 1),
    version INTEGER NOT NULL CHECK (version >= 1),
    snapshot_json TEXT NOT NULL,
    state_json TEXT NOT NULL,
    checkpoint_json TEXT,
    updated_at TEXT NOT NULL
);
