"use client";
import { useEffect, useRef, useState } from "react";
import { apiFetch } from "@/lib/api/client";
import { Button } from "@/components/ui/button";

type GraphIndexStatus = { status: string; cursor: number; total: number; error?: string | null };

function indexStatus(result: GraphIndexStatus) {
  if (result.status === "not_indexed") return "尚未建立关联索引";
  if (result.status === "failed") return result.error || "索引失败，可重试";
  return `${result.status === "completed" ? "已完成" : "待继续"} ${result.cursor}/${result.total}`;
}

export function GraphIndexControl({documentId}: {documentId: string}) {
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const stop = useRef(true);
  const building = useRef(false);
  const path = `/documents/${documentId}/graph-index`;
  useEffect(() => {
    let current = true;
    apiFetch<GraphIndexStatus>(path).then((result) => {
      if (current && !building.current) setStatus(indexStatus(result));
    }).catch(() => {
      if (current && !building.current) setStatus("暂时无法读取索引状态");
    });
    return () => { current = false; stop.current = true; };
  }, [path]);
  async function build(restart = false) {
    building.current = true;
    stop.current = false;
    setBusy(true);
    try {
      while (!stop.current) {
        const result = await apiFetch<GraphIndexStatus>(`${path}${restart ? "?restart=true" : ""}`, {method: "POST", timeout: 45000});
        restart = false;
        setStatus(result.status === "pending" ? `索引中 ${result.cursor}/${result.total}` : indexStatus(result));
        if (result.status === "failed" || result.status === "completed") break;
      }
      if (stop.current) setStatus("已暂停，可继续；当前分片完成后停止");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "索引失败，可重试");
    } finally {setBusy(false);}
  }
  return <div className="max-w-48 text-xs"><Button size="sm" variant="outline" onClick={busy ? () => {stop.current = true;} : () => build()}>{busy ? "暂停关联索引" : "建立/继续关联索引"}</Button>{!busy && status.startsWith("已完成") && <Button size="sm" variant="ghost" onClick={() => build(true)}>重建</Button>}{status && <p className="mt-1 text-muted-foreground" role="status">{status}</p>}</div>;
}
