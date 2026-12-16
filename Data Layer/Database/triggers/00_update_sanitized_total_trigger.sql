CREATE OR REPLACE FUNCTION update_sanitization_totals()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN

    UPDATE sanitization_logs
    SET
        total_detected = (
            SELECT COALESCE(SUM(occurrence_count), 0)
            FROM masking_entries
            WHERE log_id = COALESCE(NEW.log_id, OLD.log_id)
        ),

        total_masked = (
            SELECT COALESCE(SUM(occurrence_count), 0)
            FROM masking_entries
            WHERE log_id = COALESCE(NEW.log_id, OLD.log_id)
        )

    WHERE log_id = COALESCE(NEW.log_id, OLD.log_id);

    RETURN COALESCE(NEW, OLD);
END;
$$;