"""CUDA runtime result handling without importing CUDA bindings."""


def checked(result, operation):
    error, *values = result
    if int(error) != 0:
        raise RuntimeError(f'{operation}: CUDA error {error}')
    if len(values) == 1:
        return values[0]
    return tuple(values) if values else None
