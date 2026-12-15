import hashlib
import os

# Optional: use a secret salt for better security
SALT = os.getenv("HASH_SALT", "my_secret_salt")


def hash_phone_number(phone_number: str) -> str:
    """
    Hash a phone number using SHA256 with salt.
    
    Args:
        phone_number (str): Raw phone number
        
    Returns:
        str: Hashed phone number
    """
    if not phone_number:
        return None

    value = f"{phone_number}{SALT}"
    return hashlib.sha256(value.encode()).hexdigest()


def verify_phone_number(phone_number: str, hashed_value: str) -> bool:
    """
    Verify if a phone number matches a given hash
    
    Args:
        phone_number (str): Raw phone number
        hashed_value (str): Stored hash
        
    Returns:
        bool: True if match
    """
    return hash_phone_number(phone_number) == hashed_value


def hash_generic(value: str) -> str:
    """
    Generic hashing utility (for messages, IDs, etc.)
    """
    if not value:
        return None

    return hashlib.sha256(value.encode()).hexdigest()