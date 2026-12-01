import { type FormEvent, useEffect, useState } from "react";
import { type AnswerResult, ask, getHealth, type Health, staleNote } from "./api";
import CompareTab from "./CompareTab";
import ResultsTab from "./ResultsTab";
import SearchTab from "./SearchTab";

const TABS = ["Ask", "Search", "Compare", "Results"] as const;
type Tab = (typeof TABS)[number];

const STATUS_NOTES: Record<AnswerResult["status"], string> = {
  answered: "Answer (every citation and quote was found in the sources below):",
  refused: "No answer:",
  blocked: "An answer was written but failed the source checks, so it isn't shown.",
};

function AskTab() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<AnswerResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setResult(null);
    setError(null);
    try {
      setResult(await ask(question.trim()));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Request failed.");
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
      {error && <p role="status">{error}</p>}
      {result && (
        <div role="status">
          <p>
            <b>{STATUS_NOTES[result.status]}</b>
          </p>
          {result.answer && <p style={{ whiteSpace: "pre-wrap" }}>{result.answer}</p>}
          {staleNote(result) && <p>{staleNote(result)}</p>}
          {result.problems.length > 0 && (
            <>
              <p>Problems found:</p>
              <ul>
                {result.problems.map((problem) => (
                  <li key={`${problem.kind}:${problem.text}`}>
                    {problem.kind === "no_citation"
                      ? "cites none of the sources"
                      : problem.kind === "unsupported"
                        ? "the trained check found it isn't supported by what it cites"
                        : problem.kind === "overruled"
                          ? problem.text
                          : `${problem.kind} not in the sources: ${problem.text}`}
                  </li>
                ))}
              </ul>
            </>
          )}
          {result.sources.length > 0 && (
            <>
              <p>Sources searched:</p>
              <ul>
                {result.sources.map((source) => (
                  <li key={source.passage_id}>
                    [{source.passage_id}] {source.case.case_name}, {source.case.reporter_cite}
                    {source.case.decision_date && ` (${source.case.decision_date.slice(0, 4)})`}
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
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
      {tab === "Ask" && <AskTab />}
      {tab === "Search" && <SearchTab />}
      {tab === "Compare" && <CompareTab />}
      {tab === "Results" && <ResultsTab />}
      <hr />
      <small>
        {health?.disclaimer ??
          "Research prototype. This is not legal advice. Verify every citation against the primary source."}
      </small>
    </>
  );
}
