export type Health = { status: string; version: string; disclaimer: string };

export type CaseSummary = {
  case_id: string;
  case_name: string | null;
  reporter_cite: string | null;
  court: string | null;
  court_label: string | null;
  decision_date: string | null;
};

export type CaseDetail = CaseSummary & { full_text: string | null };

export type SearchResult = {
  rank: number;
  score: number;
  passage_id: string;
  text: string;
  char_start: number | null;
  char_end: number | null;
  case: CaseSummary;
};

export type SearchResponse = { question: string; results: SearchResult[] };

export type AnswerResult = {
  question: string;
  status: "answered" | "refused" | "blocked";
  answer: string | null;
  sources: SearchResult[];
  problems: { kind: string; text: string }[];
  // Year of the newest case among the sources. The checks don't know about later law.
  newest_source_year: number | null;
};

export const staleNote = (result: AnswerResult) =>
  result.status === "answered" && result.newest_source_year
    ? `Newest source: ${result.newest_source_year}. Later decisions may have changed this law; the checks can't tell.`
    : null;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new Error(detail ?? `Backend returned ${response.status}`);
  }
  return body;
}

function postQuestion<T>(path: string, question: string): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export const getHealth = () => request<Health>("/api/health");
export const ask = (question: string) => postQuestion<AnswerResult>("/api/ask", question);
export const search = (question: string) => postQuestion<SearchResponse>("/api/search", question);
export const getCase = (caseId: string) =>
  request<CaseDetail>(`/api/cases/${encodeURIComponent(caseId)}`);

export type CompareResponse = {
  question: string;
  arms: { arm: "alone" | "rag" | "full"; result: AnswerResult }[];
};
export const compare = (question: string) => postQuestion<CompareResponse>("/api/compare", question);

type Rate = number | null;
export type RetrievalRun = {
  run_id: string;
  split: string;
  scores: Record<string, Record<string, number>>;
};
export type GenerationRun = {
  run_id: string;
  label: string;
  split: string | null;
  questions?: string;
  summary: Record<
    string,
    {
      questions: number;
      status: Record<string, number>;
      answered_when_answerable: Rate;
      declined_when_unanswerable: Rate;
      unsupported_citation_rate_written: Rate;
      unsupported_citation_rate_shown: Rate;
      relevant_case_retrieved: Rate;
    }
  >;
};
export type TrainingRun = {
  run_id: string;
  command: string;
  training_loss: number;
  examples?: number;
  pairs?: number;
};
export type Results = {
  retrieval: RetrievalRun[];
  generation: GenerationRun[];
  training: TrainingRun[];
};
export const getResults = () => request<Results>("/api/results");
