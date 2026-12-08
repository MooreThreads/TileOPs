class MusaMambaKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def request_tune(self) -> None:
        return None
