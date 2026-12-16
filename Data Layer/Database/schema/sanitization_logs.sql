CREATE TABLE IF NOT EXISTS sanitization_logs (
    log_id BIGSERIAL PRIMARY KEY,
    activity_title VARCHAR(150) NOT NULL,
    input_type VARCHAR(20) NOT NULL CHECK (input_type IN ('PROMPT', 'PDF', 'IMAGE', 'DOCX')),
    status VARCHAR(20) NOT NULL DEFAULT 'COMPLETED' CHECK (status IN ('PROCESSING', 'COMPLETED', 'FAILED')),
    total_detected INTEGER NOT NULL DEFAULT 0 CHECK (total_detected >= 0),
    total_masked INTEGER NOT NULL DEFAULT 0 CHECK ( total_masked >= 0 AND total_masked <= total_detected),
    masking_method VARCHAR(30) CHECK (masking_method IN ( 'PLACEHOLDER', 'FULL_REDACTION', 'PARTIAL_MASK')),
    file_name VARCHAR(255), 
    processing_time_ms INTEGER CHECK (processing_time_ms >= 0),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Index: For recent activities
CREATE INDEX IF NOT EXISTS idx_sanitization_logs_created
ON sanitization_logs(created_at DESC);