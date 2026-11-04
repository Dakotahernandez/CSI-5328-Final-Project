import { type FormEvent, useEffect, useRef, useState } from "react";
import { type CaseDetail, type CaseSummary, getCase, search, type SearchResult } from "./api";

function caseLine(info: CaseSummary) {
  const year = info.decision_date?.slice(0, 4);
  // A U.S. Reports citation already names the Supreme Court: "448 U.S. 56 (1980)".
  const court = info.reporter_cite?.includes(" U.S. ") ? null : info.court_label;
  const details = [court, year].filter(Boolean).join(" ");
  const name = [info.case_name ?? "Unknown case", info.reporter_cite].filter(Boolean).join(", ");
  return details ? `${name} (${details})` : name;
}

function FullCase({ info, result, onBack }: {
  info: CaseDetail;
  result: SearchResult;
  onBack: () => void;
}) {
  const passage = useRef<HTMLElement>(null);
  useEffect(() => {
    passage.current?.scrollIntoView({ block: "center" });
  }, []);
  const text = info.full_text;
  const { char_start: start, char_end: end } = result;

  return (
    <>
      <button type="button" onClick={onBack}>
        Back to results
      </button>
      <h2>{caseLine(info)}</h2>
      {text === null ? (
        <p>The whole opinion isn't available for this case.</p>
      ) : start === null || end === null ? (
        <>
          <p>This passage couldn't be located in the opinion, so nothing is highlighted.</p>
          <div style={{ whiteSpace: "pre-wrap" }}>{text}</div>
        </>
      ) : (
        <div style={{ whiteSpace: "pre-wrap" }}>
          {text.slice(0, start)}
          <mark ref={passage}>{text.slice(start, end)}</mark>
          {text.slice(end)}
        </div>
      )}
    </>
  );
}

export default function SearchTab() {
  const [question, setQuestion] = useState("");
  const [results, setResults] = useState<SearchResult[] | null>(null);
  const [open, setOpen] = useState<{ info: CaseDetail; result: SearchResult } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function run<T>(work: () => Promise<T>, done: (value: T) => void) {
    setBusy(true);
    setError(null);
    try {
      done(await work());
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Request failed.");
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    setResults(null);
    run(() => search(question.trim()), (response) => setResults(response.results));
  }

  if (open) {
    return <FullCase {...open} onBack={() => setOpen(null)} />;
  }

  return (
    <>
      <form onSubmit={submit}>
        <label htmlFor="search">Search:</label>
        <br />
        <input
          id="search"
          size={60}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />{" "}
        <button type="submit" disabled={busy || !question.trim()}>
          {busy ? "Searching..." : "Search"}
        </button>
      </form>
      {error && <p role="status">{error}</p>}
      {results?.length === 0 && <p>No passages found.</p>}
      {results?.map((result) => (
        <div key={result.passage_id}>
          <hr />
          <p>
            <b>#{result.rank}</b> Score: {result.score.toFixed(2)}
            <br />
            {caseLine(result.case)}
          </p>
          <blockquote>{result.text}</blockquote>
          <button
            type="button"
            disabled={busy}
            onClick={() =>
              run(() => getCase(result.case.case_id), (info) => setOpen({ info, result }))
            }
          >
            View full case
          </button>
        </div>
      ))}
    </>
  );
}
