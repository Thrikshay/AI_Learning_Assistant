# AI Learning Assistant

An interactive learning assistant that can explain technical topics, save and
retrieve notes, quiz you, and review learning activity.

## Setup

Set `GROQ_API_KEY` and `GROQ_MODEL` in your environment or in a `.env` file in
the project root. Then run the application:

```powershell
uv run ai-learning-assistant
```

The assistant stores notes and activity in memory while it is running; this
data is not persisted after the process exits.