"""Errors at the public managed inference boundary."""

class EdgeAIError(Exception):
    """Base class for public library errors."""

class ConfigurationError(EdgeAIError, ValueError):
    pass

class ModelNotFoundError(EdgeAIError, FileNotFoundError):
    pass

class RuntimeConfigurationError(EdgeAIError, RuntimeError):
    pass

class BackendDependencyError(EdgeAIError, ImportError):
    pass

class BackendInitializationError(EdgeAIError, RuntimeError):
    pass

class InvalidInputError(EdgeAIError, ValueError):
    pass

class InvalidOutputError(EdgeAIError, ValueError):
    pass

class BackendClosedError(EdgeAIError, RuntimeError):
    pass

class InferenceExecutionError(EdgeAIError, RuntimeError):
    pass

class BackendCleanupError(EdgeAIError, RuntimeError):
    pass
