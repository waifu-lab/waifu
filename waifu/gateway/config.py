from waifu.config.gateway import GatewayAdapterRegistry


def build_builtin_gateway_adapter_registry() -> GatewayAdapterRegistry:
    from waifu.gateway.adapters import DiscordAdapter, HTTPAdapter, TelegramAdapter, WebSocketAdapter

    registry = GatewayAdapterRegistry()
    for adapter_type in (WebSocketAdapter, HTTPAdapter, DiscordAdapter, TelegramAdapter):
        registry.register(adapter_type)
    return registry
