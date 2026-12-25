from datetime import datetime

from waifu.agent.messages import HistoryUserMessage
from waifu.store.conversation import ConversationStore
from waifu_types import SessionService


class BackgroundService:
    """
    背景資料會隨歷史原樣重播，因此刪除或修改記憶後要整份作廢，模型才不會繼續看到舊內容。

    個人記憶跨對話共用，所以不比對內容，直接清掉所有對話的背景資料；代價是各對話一次快取失效。
    """

    def __init__(self, store: ConversationStore, sessions: SessionService) -> None:
        self._store = store
        self._sessions = sessions
        self.version = 0  # 進行中的回合據此得知途中有記憶被刪改

    def discard_all(self) -> None:
        self.version += 1
        self._store.clear_backgrounds()
        for session in self._sessions.list_all():
            self._forget(session.history)

    def discard_older(self, conversation_id: str, changed_at: datetime) -> None:
        """記憶檔可能在程式外被修改：只清掉這個對話中比檔案舊的背景資料。"""
        if self._store.clear_backgrounds(conversation_id, before=changed_at):
            self._forget(self._sessions.get_or_create(conversation_id).history)

    @staticmethod
    def _forget(history: list) -> None:
        for message in history:
            if isinstance(message, HistoryUserMessage):
                message.background = ""
