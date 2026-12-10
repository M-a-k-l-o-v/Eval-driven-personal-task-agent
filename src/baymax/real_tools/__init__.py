"""Real tool adapters (tool-contract/2): Notion, Google Calendar, Gmail, clipboard.

Every external effect goes through an injected interface (`HttpTransport`,
`CommandRunner`, `CredentialStore`), so tests never touch the network, a real
account, the clipboard or the Keychain.

`build_tool_adapters()` builds every enabled tool adapter from `RealToolsConfig`.
"""

from baymax.real_tools.config import RealToolsConfig, RealToolsConfigError
from baymax.real_tools.factory import build_tool_adapters

__all__ = ["RealToolsConfig", "RealToolsConfigError", "build_tool_adapters"]
