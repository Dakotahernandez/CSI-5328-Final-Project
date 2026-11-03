import { type FormEvent, useEffect, useState } from "react";
import { ask, getHealth, type Health } from "./api";
import SearchTab from "./SearchTab";

const TABS = ["Ask", "Search", "Sources", "Compare", "Results"] as const;
type Tab = (typeof TABS)[number];

const EMPTY_NOTES: Record<Exclude<Tab, "Ask" | "Search">, string> = {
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
    <form onSubmit={submit}>
      <label htmlFor="question">Legal question:</label>
      <br />
      <textarea
        id="question"
        rows={4}
        cols={60}
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
      />
      <br />
      <button type="submit" disabled={busy || !question.trim()}>
        {busy ? "Asking..." : "Ask"}
      </button>
      {message && <pre role="status">{message}</pre>}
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
    <>
      <h1>Legal QA</h1>
      <p>Status: {offline ? "backend offline" : health ? "backend connected" : "connecting..."}</p>
      <p>
        {TABS.map((name) => (
          <button
            key={name}
            type="button"
            disabled={name === tab}
            aria-current={name === tab ? "page" : undefined}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </p>
      <hr />
      {tab === "Ask" ? (
        <AskTab />
      ) : tab === "Search" ? (
        <SearchTab />
      ) : (
        <p>{EMPTY_NOTES[tab]}</p>
      )}
      <hr />
      <small>
        {health?.disclaimer ??
          "Research prototype. This is not legal advice. Verify every citation against the primary source."}
      </small>
    </>
  );
}
