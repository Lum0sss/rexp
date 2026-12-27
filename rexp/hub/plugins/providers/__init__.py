"""Built-in ProviderPlugin implementations (static-ssh, slurm-nodes, mock, cloud providers)."""
from rexp.hub.plugins.providers.autodl import AutoDLProvider
from rexp.hub.plugins.providers.mock import MockProvider
from rexp.hub.plugins.providers.mornai import MornAIProvider
from rexp.hub.plugins.providers.scnet import SCNetProvider, sign_scnet_request
from rexp.hub.plugins.providers.slurm_nodes import SlurmNodesProvider
from rexp.hub.plugins.providers.static_ssh import STATIC_SSH_CAPABILITIES, StaticSshProvider

__all__ = [
    "AutoDLProvider",
    "MockProvider",
    "MornAIProvider",
    "SCNetProvider",
    "STATIC_SSH_CAPABILITIES",
    "SlurmNodesProvider",
    "StaticSshProvider",
    "sign_scnet_request",
]
