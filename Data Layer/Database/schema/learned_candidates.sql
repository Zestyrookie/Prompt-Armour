CREATE TABLE IF NOT EXISTS learned_candidates (
    candidate_id  SERIAL PRIMARY KEY,
    anchor        TEXT NOT NULL,
    shape         TEXT NOT NULL,
    entity_type   TEXT NOT NULL,
    support       INT  NOT NULL DEFAULT 1 CHECK (support > 0),
    status        TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING','SHADOW','APPROVED','REJECTED')),
    first_seen    TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (anchor, shape, entity_type)
);

-- Length bounds — mirror MAX_ANCHOR_CHARS / MAX_VALUE_CHARS in learning.py
ALTER TABLE learned_candidates
DROP CONSTRAINT IF EXISTS chk_anchor_len;

ALTER TABLE learned_candidates
ADD CONSTRAINT chk_anchor_len
CHECK (char_length(anchor) BETWEEN 2 AND 40);

ALTER TABLE learned_candidates
DROP CONSTRAINT IF EXISTS chk_shape_len;

ALTER TABLE learned_candidates
ADD CONSTRAINT chk_shape_len
CHECK (char_length(shape) BETWEEN 1 AND 200);

-- PRIVACY BACKSTOP. An anchor is label WORDS; a digit in it would mean
-- a value leaked into the anchor — exactly what anchor_before() guards
-- against in Python. Enforced here too so a future edit to that
-- function cannot silently start storing values.
ALTER TABLE learned_candidates 
DROP CONSTRAINT IF EXISTS chk_anchor_no_digits;

ALTER TABLE learned_candidates
ADD CONSTRAINT chk_anchor_no_digits
CHECK (anchor !~ '[0-9]');

-- first_seen is set once; last_seen moves forward on each upsert.
ALTER TABLE learned_candidates 
DROP CONSTRAINT IF EXISTS chk_seen_order;

ALTER TABLE learned_candidates
ADD CONSTRAINT chk_seen_order
CHECK (last_seen >= first_seen);

-- Index:
CREATE INDEX IF NOT EXISTS idx_candidates_review
ON learned_candidates (status, support DESC);