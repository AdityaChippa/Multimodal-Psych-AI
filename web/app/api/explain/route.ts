/**
 * Server-side Groq route: turns SHAP values, Grad-CAM regions and modality
 * attention weights into one plain-language paragraph.
 *
 * The API key is read server-side only and never reaches the client. Without a
 * key the route returns a deterministic template built from the same numbers,
 * so the feature degrades to something honest rather than disappearing.
 */
import { NextResponse } from "next/server";

export const runtime = "nodejs";

interface ExplainRequest {
  predictedClass: string;
  confidence: number;
  modalityWeights?: Record<string, number>;
  topFeatures?: { feature: string; shap: number }[];
  emotions?: { facial?: string; speech?: string };
  scores?: Record<string, number>;
}

function fallback(body: ExplainRequest): string {
  const parts: string[] = [];
  parts.push(
    `The model predicted ${body.predictedClass.replace(/_/g, " ")} with `
    + `${(body.confidence * 100).toFixed(1)}% calibrated confidence.`,
  );
  if (body.modalityWeights) {
    const ranked = Object.entries(body.modalityWeights).sort((a, b) => b[1] - a[1]);
    parts.push(
      `Attention was distributed as ${ranked.map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(", ")}, `
      + `so the ${ranked[0][0]} branch carried the most weight for this participant.`,
    );
  }
  if (body.topFeatures?.length) {
    const pushing = body.topFeatures.filter((f) => f.shap > 0).slice(0, 3).map((f) => f.feature);
    if (pushing.length) parts.push(`The features pushing hardest toward this class were ${pushing.join(", ")}.`);
  }
  if (body.scores) {
    parts.push(
      `Estimated severity: ${Object.entries(body.scores).map(([k, v]) => `${k.split("_")[0]} ${v.toFixed(1)}`).join(", ")}.`,
    );
  }
  parts.push("This is a research prototype output, not a clinical assessment.");
  return parts.join(" ");
}

export async function POST(request: Request) {
  let body: ExplainRequest;
  try {
    body = (await request.json()) as ExplainRequest;
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const key = process.env.GROQ_API_KEY;
  if (!key) {
    return NextResponse.json({ explanation: fallback(body), source: "template" });
  }

  try {
    const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
      body: JSON.stringify({
        model: process.env.GROQ_MODEL ?? "llama-3.1-8b-instant",
        temperature: 0.2,
        max_tokens: 220,
        messages: [
          {
            role: "system",
            content:
              "You explain the output of a research machine-learning model that estimates "
              + "stress level from facial, speech and physiological indicators. Write ONE "
              + "short paragraph in plain English describing what drove this particular "
              + "prediction, referring only to the numbers provided. Never diagnose, never "
              + "give medical advice, never address the reader as a patient. End by noting "
              + "this is a research prototype and not a clinical assessment.",
          },
          { role: "user", content: JSON.stringify(body) },
        ],
      }),
    });

    if (!response.ok) throw new Error(`Groq returned ${response.status}`);
    const payload = await response.json();
    const explanation = payload.choices?.[0]?.message?.content?.trim();
    if (!explanation) throw new Error("empty completion");
    return NextResponse.json({ explanation, source: "groq" });
  } catch {
    // A provider outage must not break the page; fall back silently to the
    // template, which is built from the identical numbers.
    return NextResponse.json({ explanation: fallback(body), source: "template" });
  }
}
