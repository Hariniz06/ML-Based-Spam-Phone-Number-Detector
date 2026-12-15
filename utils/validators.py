class ValidationError(Exception):
    pass

def require_fields(payload, fields):
    for field in fields:
        if field not in payload:
            raise ValidationError(f"Missing field: {field}")

def validate_call_logs(call_logs):
    if call_logs is None:
        return []
    if not isinstance(call_logs, list):
        raise ValidationError("call_logs must be a list")
    return call_logs