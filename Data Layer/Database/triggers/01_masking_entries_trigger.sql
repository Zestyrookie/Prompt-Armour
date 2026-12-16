DROP TRIGGER IF EXISTS trg_update_sanitization_totals
ON masking_entries;

CREATE TRIGGER trg_update_sanitization_totals
AFTER INSERT OR UPDATE OR DELETE
ON masking_entries
FOR EACH ROW
EXECUTE FUNCTION update_sanitization_totals();