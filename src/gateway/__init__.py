"""
Model Gateway package providing decoupled HTTP interfaces to local model serving infrastructure.
"""
from src.gateway.model_gateway import ModelGateway
from src.gateway.base import ModelUnavailableError, GatewayError

__all__ = ["ModelGateway", "ModelUnavailableError", "GatewayError"]
