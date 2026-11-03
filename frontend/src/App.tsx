import { type FormEvent, useEffect, useState } from "react";
import { ask, getHealth, type Health } from "./api";

const TABS = ["Ask", "Sources", "Compare", "Results"] as const;
type Tab = (typeof TABS)[number];

const EMPTY_NOTES: Record<Exclude<Tab, "Ask">, string> = {
  Sources: "The passages behind an answer, and which citations passed the check, will appear here.",
  Compare: "The same question answered by this system and each baseline will appear here.",
  Results: "Charts from the experiments will appear here.",
};

function AskTab() {
  const [question, setQuestion] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      setMessage(JSON.stringify(await ask(question.trim()), null, 2));
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Request failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="ask">
      <label htmlFor="question">Legal question</label>
      <textarea
        id="question"
        rows={4}
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
      />
      <button type="submit" disabled={busy || !question.trim()}>
        {busy ? "Asking…" : "Ask"}
      </button>
      {message && (
        <p className="notice" role="status">
          {message}
        </p>
      )}
    </form>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("Ask");
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setOffline(true));
  }, []);

  return (
    <div className="page">
      <header>
        <h1>Legal QA</h1>
        <span className={offline ? "status bad" : "status"}>
          {offline ? "Backend offline" : health ? "Backend connected" : "Connecting…"}
        </span>
      </header>
      <nav aria-label="Sections">
        {TABS.map((name) => (
          <button
            key={name}
            type="button"
            className={name === tab ? "tab active" : "tab"}
            aria-current={name === tab ? "page" : undefined}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </nav>
      <main>
        {tab === "Ask" ? <AskTab /> : <p className="empty">{EMPTY_NOTES[tab]}</p>}
      </main>
      <footer>
        {health?.disclaimer ??
          "Research prototype. This is not legal advice. Verify every citation against the primary source."}
      </footer>
    </div>
  );
}
