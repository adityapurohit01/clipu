"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { patchClipTextLayout } from "@/lib/api";
import { ClipManifest, DepthHeroBeat, TextLayoutConfig } from "@/types/manifest";

export interface StudioSnapshot {
  textLayout: TextLayoutConfig | null;
  manifest: ClipManifest | null;
  heroBeats: DepthHeroBeat[];
}

const MAX_HISTORY_STEPS = 30;

function cloneSnapshot(snap: StudioSnapshot): StudioSnapshot {
  return {
    textLayout: snap.textLayout ? structuredClone(snap.textLayout) : null,
    manifest: snap.manifest ? structuredClone(snap.manifest) : null,
    heroBeats: structuredClone(snap.heroBeats || []),
  };
}

export function useClipStudioState(params: {
  jobId: string;
  clipId: string;
  initialTextLayout: TextLayoutConfig | null;
  initialManifest: ClipManifest | null;
  initialHeroBeats: DepthHeroBeat[];
  initialRenderState?: string;
  clipKey: string;
}) {
  const {
    jobId,
    clipId,
    initialTextLayout,
    initialManifest,
    initialHeroBeats,
    initialRenderState = "preview_ready",
    clipKey,
  } = params;

  const [textLayoutDraft, setTextLayoutDraft] = useState<TextLayoutConfig | null>(
    initialTextLayout
  );
  const [manifestDraft, setManifestDraft] = useState<ClipManifest | null>(
    initialManifest
  );
  const [heroBeatsDraft, setHeroBeatsDraft] = useState<DepthHeroBeat[]>(
    initialHeroBeats
  );
  const [renderState, setRenderState] = useState<string>(initialRenderState);
  const [savingTextLayout, setSavingTextLayout] = useState(false);
  const [textLayoutDirty, setTextLayoutDirty] = useState(false);
  const [showPersonMap, setShowPersonMap] = useState(false);

  const undoStackRef = useRef<StudioSnapshot[]>([]);
  const redoStackRef = useRef<StudioSnapshot[]>([]);
  const [historyVersion, setHistoryVersion] = useState(0);

  const liveRef = useRef<StudioSnapshot>({
    textLayout: initialTextLayout,
    manifest: initialManifest,
    heroBeats: initialHeroBeats,
  });
  liveRef.current = {
    textLayout: textLayoutDraft,
    manifest: manifestDraft,
    heroBeats: heroBeatsDraft,
  };

  const dragPendingCommitRef = useRef<boolean>(false);
  const layoutSaveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastClipKeyRef = useRef<string>("");

  // Reset drafts & history when switching clips or after render_version bumps
  useEffect(() => {
    if (lastClipKeyRef.current === clipKey) return;
    lastClipKeyRef.current = clipKey;
    if (layoutSaveTimerRef.current) clearTimeout(layoutSaveTimerRef.current);
    setTextLayoutDraft(initialTextLayout ? structuredClone(initialTextLayout) : null);
    setManifestDraft(initialManifest ? structuredClone(initialManifest) : null);
    setHeroBeatsDraft(structuredClone(initialHeroBeats || []));
    setRenderState(initialRenderState || "preview_ready");
    setTextLayoutDirty(initialRenderState === "dirty_layout");
    undoStackRef.current = [];
    redoStackRef.current = [];
    dragPendingCommitRef.current = false;
    setHistoryVersion((v) => v + 1);
  }, [clipKey, initialTextLayout, initialManifest, initialHeroBeats, initialRenderState]);

  const scheduleTextLayoutSave = useCallback(
    (nextLayout: TextLayoutConfig) => {
      setTextLayoutDirty(true);
      setRenderState((prev) => (prev === "baking" ? prev : "dirty_layout"));
      if (layoutSaveTimerRef.current) clearTimeout(layoutSaveTimerRef.current);
      if (!jobId || !clipId) return;
      layoutSaveTimerRef.current = setTimeout(async () => {
        setSavingTextLayout(true);
        try {
          const res = await patchClipTextLayout(jobId, clipId, nextLayout);
          if (res?.render_state) {
            setRenderState(res.render_state);
          }
        } catch {
          // Non-blocking; Bake HD sends full draft anyway
        } finally {
          setSavingTextLayout(false);
        }
      }, 350);
    },
    [jobId, clipId]
  );

  const pushUndoSnapshot = useCallback((snap?: StudioSnapshot) => {
    const entry = cloneSnapshot(snap || liveRef.current);
    undoStackRef.current = [
      ...undoStackRef.current.slice(-(MAX_HISTORY_STEPS - 1)),
      entry,
    ];
    redoStackRef.current = [];
    setHistoryVersion((v) => v + 1);
  }, []);

  const beginDragGesture = useCallback(() => {
    dragPendingCommitRef.current = true;
  }, []);

  const endDragGesture = useCallback(() => {
    dragPendingCommitRef.current = false;
  }, []);

  const updateTextLayout = useCallback(
    (
      nextOrUpdater:
        | TextLayoutConfig
        | ((prev: TextLayoutConfig | null) => TextLayoutConfig | null),
      opts?: { recordHistory?: boolean; isDragging?: boolean }
    ) => {
      const curr = liveRef.current;
      const nextLayout =
        typeof nextOrUpdater === "function"
          ? nextOrUpdater(curr.textLayout)
          : nextOrUpdater;
      if (!nextLayout) return;

      if (opts?.isDragging) {
        if (dragPendingCommitRef.current) {
          pushUndoSnapshot(curr);
          dragPendingCommitRef.current = false;
        }
      } else if (opts?.recordHistory !== false) {
        pushUndoSnapshot(curr);
      }

      setTextLayoutDraft(nextLayout);
      liveRef.current = { ...curr, textLayout: nextLayout };
      scheduleTextLayoutSave(nextLayout);
    },
    [pushUndoSnapshot, scheduleTextLayoutSave]
  );

  const updateManifest = useCallback(
    (
      nextOrUpdater:
        | ClipManifest
        | ((prev: ClipManifest | null) => ClipManifest | null),
      opts?: { recordHistory?: boolean }
    ) => {
      const curr = liveRef.current;
      const nextManifest =
        typeof nextOrUpdater === "function"
          ? nextOrUpdater(curr.manifest)
          : nextOrUpdater;
      if (!nextManifest) return;

      if (opts?.recordHistory !== false) {
        pushUndoSnapshot(curr);
      }
      setManifestDraft(nextManifest);
      liveRef.current = { ...curr, manifest: nextManifest };
    },
    [pushUndoSnapshot]
  );

  const updateHeroBeats = useCallback(
    (
      nextOrUpdater:
        | DepthHeroBeat[]
        | ((prev: DepthHeroBeat[]) => DepthHeroBeat[]),
      opts?: { recordHistory?: boolean }
    ) => {
      const curr = liveRef.current;
      const nextBeats =
        typeof nextOrUpdater === "function"
          ? nextOrUpdater(curr.heroBeats)
          : nextOrUpdater;

      if (opts?.recordHistory !== false) {
        pushUndoSnapshot(curr);
      }
      setHeroBeatsDraft(nextBeats);
      liveRef.current = { ...curr, heroBeats: nextBeats };
    },
    [pushUndoSnapshot]
  );

  const undo = useCallback(() => {
    if (undoStackRef.current.length === 0) return;
    const prevSnap = undoStackRef.current[undoStackRef.current.length - 1];
    undoStackRef.current = undoStackRef.current.slice(0, -1);
    redoStackRef.current = [
      ...redoStackRef.current.slice(-(MAX_HISTORY_STEPS - 1)),
      cloneSnapshot(liveRef.current),
    ];

    setTextLayoutDraft(prevSnap.textLayout);
    setManifestDraft(prevSnap.manifest);
    setHeroBeatsDraft(prevSnap.heroBeats);
    liveRef.current = cloneSnapshot(prevSnap);
    if (prevSnap.textLayout) {
      scheduleTextLayoutSave(prevSnap.textLayout);
    }
    setHistoryVersion((v) => v + 1);
  }, [scheduleTextLayoutSave]);

  const redo = useCallback(() => {
    if (redoStackRef.current.length === 0) return;
    const nextSnap = redoStackRef.current[redoStackRef.current.length - 1];
    redoStackRef.current = redoStackRef.current.slice(0, -1);
    undoStackRef.current = [
      ...undoStackRef.current.slice(-(MAX_HISTORY_STEPS - 1)),
      cloneSnapshot(liveRef.current),
    ];

    setTextLayoutDraft(nextSnap.textLayout);
    setManifestDraft(nextSnap.manifest);
    setHeroBeatsDraft(nextSnap.heroBeats);
    liveRef.current = cloneSnapshot(nextSnap);
    if (nextSnap.textLayout) {
      scheduleTextLayoutSave(nextSnap.textLayout);
    }
    setHistoryVersion((v) => v + 1);
  }, [scheduleTextLayoutSave]);

  // Keyboard Undo / Redo: Ctrl/Cmd+Z & Ctrl/Cmd+Shift+Z
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const key = e.key.toLowerCase();
      if (key === "z" && !e.shiftKey) {
        e.preventDefault();
        undo();
      } else if ((key === "z" && e.shiftKey) || (key === "y" && !e.shiftKey)) {
        e.preventDefault();
        redo();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undo, redo]);

  return {
    textLayoutDraft,
    setTextLayoutDraft,
    manifestDraft,
    setManifestDraft,
    heroBeatsDraft,
    setHeroBeatsDraft,
    renderState,
    setRenderState,
    savingTextLayout,
    textLayoutDirty,
    setTextLayoutDirty,
    showPersonMap,
    setShowPersonMap,
    canUndo: undoStackRef.current.length > 0 && historyVersion >= 0,
    canRedo: redoStackRef.current.length > 0 && historyVersion >= 0,
    undoCount: undoStackRef.current.length,
    redoCount: redoStackRef.current.length,
    undo,
    redo,
    beginDragGesture,
    endDragGesture,
    updateTextLayout,
    updateManifest,
    updateHeroBeats,
  };
}
