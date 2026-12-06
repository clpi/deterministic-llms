"""Resource-limit bootstrap executed after child exec, safe with parent threads.

This preserves the existing process limits; it is not filesystem or network
isolation. No Python callback runs between fork and exec in the parent launcher.
"""


def limited_source(source, cpu_seconds, address_bytes=1 << 30):
    if type(cpu_seconds) is not int or cpu_seconds <= 0:
        raise ValueError("positive integer CPU limit required")
    if type(address_bytes) is not int or address_bytes <= 0:
        raise ValueError("positive integer address-space limit required")
    return (
        "import resource as _prlm_limits\n"
        f"_prlm_limits.setrlimit(_prlm_limits.RLIMIT_AS, ({address_bytes}, {address_bytes}))\n"
        f"_prlm_limits.setrlimit(_prlm_limits.RLIMIT_CPU, ({cpu_seconds}, {cpu_seconds}))\n"
        "del _prlm_limits\n" + source
    )
