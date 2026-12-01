import { type FormEvent, useState } from "react";
import { type CompareResponse, compare, staleNote } from "./api";

const ARM_NAMES = {
  alone: "Gemma alone (no sources)",
  rag: "Standard RAG (sources, no checks)",
  full: "Full system (sources and checks)",
};

const STATUS = {
  answered: "Answered",
  refused: "Refused",
  blocked: "Blocked: failed the source checks, so the answer isn't shown",
};

export default function CompareTab() {
  const [question, setQuestion] = useState("");
  const [response, setResponse] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setResponse(null);
    setError(null);
    try {
      setResponse(await compare(question.trim()));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Request failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <form onSubmit={submit}>
        <label htmlFor="compare-question">Question to answer three ways:</label>
        <br />
        <textarea
          id="compare-question"
          rows={3}
          cols={60}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
        <br />
        <button type="submit" disabled={busy || !question.trim()}>
          {busy ? "Answering three times..." : "Compare"}
        </button>
      </form>
      {error && <p role="status">{error}</p>}
      {response?.arms.map(({ arm, result }) => (
        <div key={arm}>
          <hr />
          <h3>{ARM_NAMES[arm]}</h3>
          <p>
            <b>{STATUS[result.status]}</b>
          </p>
          {result.answer && <p style={{ whiteSpace: "pre-wrap" }}>{result.answer}</p>}
          {staleNote(result) && <p>{staleNote(result)}</p>}
          {result.problems.length > 0 && (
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
          )}
        </div>
      ))}
    </>
  );
}
