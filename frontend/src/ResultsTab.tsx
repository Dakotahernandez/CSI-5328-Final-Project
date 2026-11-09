import { useEffect, useState } from "react";
import { getResults, type Results } from "./api";

const percent = (value: number | null | undefined) =>
  value === null || value === undefined ? "-" : `${Math.round(value * 100)}%`;

export default function ResultsTab() {
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getResults()
      .then(setResults)
      .catch((failure) => setError(failure instanceof Error ? failure.message : "Failed."));
  }, []);

  if (error) return <p role="status">{error}</p>;
  if (!results) return <p>Loading...</p>;

  return (
    <>
      <h2>Search: is the passage a judge cited in the top results?</h2>
      {results.retrieval.length === 0 && <p>No retrieval runs yet.</p>}
      {results.retrieval.map((run) => (
        <table key={run.run_id} border={1} cellPadding={4}>
          <caption>
            {run.split} split, {run.run_id}
          </caption>
          <thead>
            <tr>
              <th>Retriever</th>
              {Object.keys(Object.values(run.scores)[0] ?? {}).map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(run.scores).map(([name, scores]) => (
              <tr key={name}>
                <td>{name.split("/").pop()}</td>
                {Object.values(scores).map((value, i) => (
                  <td key={i}>{value.toFixed(3)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ))}

      <h2>Answers</h2>
      {results.generation.length === 0 && <p>No answer runs yet.</p>}
      {results.generation.length > 0 && (
        <table border={1} cellPadding={4}>
          <thead>
            <tr>
              <th>Setup</th>
              <th>Split</th>
              <th>Mode</th>
              <th>Answered (answerable)</th>
              <th>Declined (unanswerable)</th>
              <th>Unsupported citations written</th>
              <th>Unsupported citations shown</th>
              <th>Relevant case found</th>
            </tr>
          </thead>
          <tbody>
            {results.generation.flatMap((run) =>
              Object.entries(run.summary).map(([arm, s]) => (
                <tr key={`${run.run_id}-${arm}`}>
                  <td>{run.label}</td>
                  <td>{run.split}</td>
                  <td>{arm}</td>
                  <td>{percent(s.answered_when_answerable)}</td>
                  <td>{percent(s.declined_when_unanswerable)}</td>
                  <td>{percent(s.unsupported_citation_rate_written)}</td>
                  <td>{percent(s.unsupported_citation_rate_shown)}</td>
                  <td>{percent(s.relevant_case_retrieved)}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      )}

      <h2>Training</h2>
      <table border={1} cellPadding={4}>
        <thead>
          <tr>
            <th>Run</th>
            <th>Model</th>
            <th>Examples</th>
            <th>Average training loss</th>
          </tr>
        </thead>
        <tbody>
          {results.training.map((run) => (
            <tr key={run.run_id}>
              <td>{run.run_id}</td>
              <td>{run.command.replace("train ", "")}</td>
              <td>{run.examples ?? run.pairs ?? "-"}</td>
              <td>{run.training_loss.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
