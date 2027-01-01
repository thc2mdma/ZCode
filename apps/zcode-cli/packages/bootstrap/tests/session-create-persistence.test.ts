import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { createSqliteSessionStore } from "@zcode/adapters/storage";
import { createSessionId, SESSION_ENTRY_MODEL_SELECTION } from "@zcode/contracts";
import { zcodeProtocolMethods, type ZCodeProtocolMessage } from "@zcode/shared";
import type { ZCodeApp } from "../src/app/types.js";
import { ZCodeProtocolAgentServer } from "../src/zcode-protocol/server.js";
import {
  createRegistryBackedTestApp,
  createTestProviderRegistry,
} from "./helpers/registry-backed-test-app.js";

async function withServer(
  run: (fixture: {
    call: (
      method: string,
      params: Record<string, unknown>,
    ) => ReturnType<ZCodeProtocolAgentServer["handleMessage"]>;
    currentApp: () => ZCodeApp;
    reader: DatabaseSync;
    workspace: { workspacePath: string; workspaceKey: string };
    store: Awaited<ReturnType<typeof createSqliteSessionStore>>;
  }) => Promise<void>,
) {
  const root = await mkdtemp(join(tmpdir(), "zcode-session-create-"));
  const dbPath = join(root, "sessions.sqlite");
  const store = await createSqliteSessionStore({ dbPath });
  const reader = new DatabaseSync(dbPath);
  const workspace = { workspacePath: root, workspaceKey: root };
  let id = 0;
  let app: ZCodeApp;
  const server = new ZCodeProtocolAgentServer({
    cwd: root,
    sessionStore: store,
    createZCodeApp: async (options) =>
      (app = await createRegistryBackedTestApp({
        ...options,
        providerRegistry: createTestProviderRegistry([{ providerId: "zai", modelId: "glm-4.6" }]),
        env: { ZCODE_STORAGE_DIR: root },
        skipUserConfig: true,
        modelExecutor: {
          async generateText() {
            return {
              finishReason: "stop",
              text: "ok",
              usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
            };
          },
        },
      })),
  });
  const call = (method: string, params: Record<string, unknown>) =>
    server.handleMessage({ id: ++id, method, params } as ZCodeProtocolMessage);
  try {
    await run({ call, currentApp: () => app, reader, workspace, store });
  } finally {
    await server.shutdown();
    reader.close();
    store.close();
    await rm(root, { recursive: true, force: true });
  }
}

it.each([undefined, "immediate"] as const)(
  "commits the %s parent before returning its ID",
  async (persistence) => {
    await withServer(async ({ call, reader, workspace, store }) => {
      const sessionId = createSessionId("immediate");
      expect(
        await call(zcodeProtocolMethods.sessionCreate, { workspace, sessionId, persistence }),
      ).toHaveProperty("result");
      expect(
        reader.prepare("select title_source from session where id = ?").get(sessionId),
      ).toMatchObject({ title_source: "default" });
      const model = { providerId: "zai", modelId: "glm-4.6", options: { reasoningLevel: "low" } };
      expect(await call(zcodeProtocolMethods.sessionSetModel, { sessionId, model })).toHaveProperty(
        "result",
      );
      expect(
        await store.sessionEntries?.({ sessionID: sessionId, type: SESSION_ENTRY_MODEL_SELECTION }),
      ).toMatchObject([{ data: model }]);
    });
  },
);

it("rejects a missing parent, releases the failed ID, and keeps deferred creation lazy", async () => {
  await withServer(async ({ call, reader, workspace }) => {
    const sessionId = createSessionId("fault");
    reader.exec(
      "create trigger ignore_new_session before insert on session begin select raise(ignore); end",
    );
    expect(
      await call(zcodeProtocolMethods.sessionCreate, {
        sessionId,
        workspace,
        persistence: "immediate",
      }),
    ).toHaveProperty("error");
    expect(reader.prepare("select id from session where id=?").get(sessionId)).toBeUndefined();
    reader.exec("drop trigger ignore_new_session");
    expect(
      await call(zcodeProtocolMethods.sessionCreate, {
        sessionId,
        workspace,
        persistence: "immediate",
      }),
    ).toHaveProperty("result");
    const draftId = createSessionId("draft");
    expect(
      await call(zcodeProtocolMethods.sessionCreate, {
        sessionId: draftId,
        workspace,
        persistence: "deferred",
      }),
    ).toHaveProperty("result");
    expect(reader.prepare("select id from session where id=?").get(draftId)).toBeUndefined();
  });
});

it.each(["live", "resumed", "renamed"] as const)(
  "keeps the normal first-input title for a %s immediate session",
  async (state) => {
    await withServer(async ({ call, currentApp, reader, store, workspace }) => {
      const sessionId = createSessionId("first-input");
      expect(
        await call(zcodeProtocolMethods.sessionCreate, { sessionId, workspace }),
      ).toHaveProperty("result");
      const model = { providerId: "zai", modelId: "glm-4.6", options: { reasoningLevel: "low" } };
      expect(await call(zcodeProtocolMethods.sessionSetModel, { sessionId, model })).toHaveProperty(
        "result",
      );
      if (state === "resumed") {
        expect(await call(zcodeProtocolMethods.sessionClose, { sessionId })).toHaveProperty(
          "result",
        );
        expect(
          await call(zcodeProtocolMethods.sessionResume, { sessionId, workspace }),
        ).toHaveProperty("result");
      }
      if (state === "renamed")
        await store.updateSession({ id: sessionId, title: "My title", titleSource: "custom" });
      await currentApp().runtime.executeTurn("First real prompt");
      expect(
        reader.prepare("select title, title_source from session where id=?").get(sessionId),
      ).toMatchObject(
        state === "renamed"
          ? { title: "My title", title_source: "custom" }
          : { title: "First real prompt", title_source: "first_input" },
      );
    });
  },
);

it.each(["abort", "ignore"] as const)(
  "rolls back a %s during the initial model/entry write and retries the same ID",
  async (failure) => {
    await withServer(async ({ call, reader, store, workspace }) => {
      const sessionId = createSessionId("entry-fault");
      const params = {
        sessionId,
        workspace,
        persistence: "immediate",
        model: { providerId: "zai", modelId: "glm-4.6", options: { reasoningLevel: "low" } },
        thoughtLevel: "high",
      };
      const action =
        failure === "abort" ? "raise(abort, 'fixture entry write failed')" : "raise(ignore)";
      reader.exec(
        `create trigger block_initial_entry before insert on session_entry begin select ${action}; end`,
      );
      expect(await call(zcodeProtocolMethods.sessionCreate, params)).toMatchObject({
        error: {
          message: expect.stringContaining(
            failure === "abort"
              ? "fixture entry write failed"
              : "Session entry not found after write",
          ),
        },
      });
      expect(reader.prepare("select id from session where id=?").get(sessionId)).toBeUndefined();
      expect(
        reader.prepare("select id from session_entry where session_id=?").all(sessionId),
      ).toEqual([]);
      reader.exec("drop trigger block_initial_entry");
      const retry = await call(zcodeProtocolMethods.sessionCreate, params);
      expect(retry, JSON.stringify(retry)).toHaveProperty("result");
      expect(
        await store.sessionEntries?.({ sessionID: sessionId, type: SESSION_ENTRY_MODEL_SELECTION }),
      ).toMatchObject([{ data: { ...params.model, options: { reasoningLevel: "high" } } }]);
    });
  },
);

it("preserves the winning parent's title when a second writer presents the same ID", async () => {
  await withServer(async ({ call, reader, store, workspace }) => {
    const sessionId = createSessionId("existing");
    expect(await call(zcodeProtocolMethods.sessionCreate, { sessionId, workspace })).toHaveProperty(
      "result",
    );
    const existing = await store.getSession(sessionId);
    if (!existing) throw new Error("missing winner");
    await expect(
      store.commitNewSession!({ ...existing, title: "losing title" }, []),
    ).rejects.toThrow("already exists");
    expect(reader.prepare("select title from session where id=?").get(sessionId)).toMatchObject({
      title: existing.title,
    });
  });
});

it("uses the first external activity as the title without waiting for a normal model turn", async () => {
  await withServer(async ({ call, currentApp, reader, workspace }) => {
    const sessionId = createSessionId("external");
    expect(await call(zcodeProtocolMethods.sessionCreate, { workspace, sessionId })).toHaveProperty(
      "result",
    );
    await currentApp().runtime.ensureSessionPersistedForExternalActivity("First external activity");
    expect(
      reader.prepare("select title, title_source from session where id=?").get(sessionId),
    ).toMatchObject({
      title: "First external activity",
      title_source: "first_input",
    });
  });
});

it("commits the initial structured model selection before a cold reader or first turn", async () => {
  await withServer(async ({ call, store, workspace }) => {
    const sessionId = createSessionId("model-on-create");
    const model = { providerId: "zai", modelId: "glm-4.6", options: { reasoningLevel: "medium" } };
    expect(
      await call(zcodeProtocolMethods.sessionCreate, { sessionId, workspace, model }),
    ).toHaveProperty("result");
    expect(
      await store.sessionEntries?.({ sessionID: sessionId, type: SESSION_ENTRY_MODEL_SELECTION }),
    ).toMatchObject([{ data: model }]);
  });
});
