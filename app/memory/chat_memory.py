class ConversationMemory:
    def __init__(self):
        self.history = []

    def add(self, role, content):
        self.history.append({"role": role, "content": content})

    def get_context(self):
        history_text = ""
        for msg in self.history:
            history_text += f"{msg['role'].upper()}: {msg['content']}\n"
        return history_text
