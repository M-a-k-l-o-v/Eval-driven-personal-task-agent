"""Real tool adapters (tool-contract/2): Notion, Google Calendar, Gmail, clipboard.

Every external effect goes through an injected interface (`HttpTransport`,
`CommandRunner`, `CredentialStore`), so tests never touch the network, a real
account, the clipboard or the Keychain.
"""
