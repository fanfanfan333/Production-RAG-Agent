import type { ChatMessage, ConversationMessage } from "@/lib/types";

/** Keep normalized evidence metadata from earlier turns, including refusals. */
export function restoreChatMessages(
  history: ConversationMessage[],
  createId: () => string,
): ChatMessage[] {
  return history.map((message) => ({ ...message, id: createId() }));
}
