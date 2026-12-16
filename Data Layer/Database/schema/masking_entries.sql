CREATE TABLE IF NOT EXISTS masking_entries (
    entry_id BIGSERIAL PRIMARY KEY,
    log_id BIGINT NOT NULL,
    entity_type VARCHAR(50) NOT NULL CHECK (entity_type IN ('EMAIL','PHONE','SSN','ADDRESS','CREDIT_CARD','PERSON','API_KEY','PASSWORD','MEDICAL_DATA','OTHER')),
    detection_method VARCHAR(30) NOT NULL CHECK (detection_method IN ('REGEX','PRESIDIO','OCR','OLLAMA_VISION')),
    masking_method VARCHAR(30) NOT NULL CHECK (masking_method IN ('PLACEHOLDER','FULL_REDACTION','PARTIAL_MASK')),
    occurrence_count INTEGER NOT NULL DEFAULT 1 CHECK (occurrence_count > 0),
    confidence DECIMAL(4,3) CHECK (confidence >= 0 AND confidence <= 1),
    FOREIGN KEY (log_id) REFERENCES sanitization_logs(log_id) ON DELETE CASCADE
);

ALTER TABLE masking_entries
DROP CONSTRAINT IF EXISTS masking_entries_detection_method_check;

ALTER TABLE masking_entries
ADD CONSTRAINT masking_entries_detection_method_check
CHECK (detection_method ~ '^[A-Z_+]{1,32}$');

ALTER TABLE masking_entries
ALTER COLUMN detection_method TYPE VARCHAR(32);

-- Index:
CREATE INDEX IF NOT EXISTS idx_masking_entries_log
ON masking_entries(log_id);

CREATE INDEX IF NOT EXISTS idx_masking_entries_entity
ON masking_entries(entity_type);

CREATE UNIQUE INDEX IF NOT EXISTS uq_masking_entries_unique_detection
ON masking_entries (
    log_id,
    entity_type,
    detection_method,
    masking_method
);