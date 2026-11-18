"""numsense: quantity vs. symbol number representations across vision architectures."""

try:  # Use the OS certificate store so HF / torchvision downloads work behind TLS proxies.
    import truststore

    truststore.inject_into_ssl()
except Exception:  # pragma: no cover - optional
    pass

__version__ = "0.1.0"
