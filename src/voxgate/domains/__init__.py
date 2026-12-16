"""Domains: what voxgate knows about one kind of call. The harness itself is domain-free.

* `entities` — typed entities (names, dates, times, counts, spelled letters): how each is
  spoken, parsed back from a transcript, rendered for TTS, and misheard by an ASR.
* `slots` — a generic slot-filling domain engine: configure intents, slots and tools, and get a
  scripted caller, a classifier for the agent's questions, and a reference rule-based agent.
* `reservations` — the neutral reference domain shipped with voxgate.
"""
