/**
 * Central live healing for leaked reasoning markup in the visible text channel.
 *
 * Some providers emit their canonical reasoning idioms (` ```thinking `,
 * `<think>`, Gemma/Harmony channels, …) into the *visible* text stream instead
 * of a structured thinking part. {@link wrapLeakedThinkingStream} re-projects a
 * provider stream into a fresh {@link AssistantMessageEventStream}, splitting the
 * leaked fences out into proper `thinking` blocks *live* as deltas arrive.
 *
 * Applied to every provider stream *except* official first-party endpoints
 * (the official Anthropic API and the official OpenAI / OpenAI-Codex endpoints),
 * which return structured thinking and never leak — `healLeakedThinking` in
 * `../stream.ts` gates the wrap so the healer cannot misfire on legitimate
 * fenced content those models emit as visible text.
 *
 * The healing is idempotent: a second pass over already-clean text finds no
 * fences, so wrapping a provider that already heals (or wrapping twice) is a
 * harmless pass-through. Signatures are load-bearing for Google/Gemini/Vertex
 * thought round-tripping, so text sub-blocks carry the source `textSignature`,
 * forwarded thinking blocks their `thinkingSignature`, and forwarded tool calls
 * their `thoughtSignature`.
 *
 * Modeled on {@link wrapInbandToolStream} / `InbandStreamProjector` in
 * `../dialect/owned-stream.ts`, minus all in-band tool-call grammar: tool-call
 * events are forwarded verbatim.
 */

import type { AssistantMessage, ImageContent, TextContent, ThinkingContent, ToolCall } from "../types";
import {
	clearStreamingPartialJson,
	getStreamingPartialJson,
	type StreamingPartialJsonCarrier,
	setStreamingPartialJson,
} from "./block-symbols";
import { AssistantMessageEventStream } from "./event-stream";
import { StreamMarkupHealing, type StreamMarkupHealingEvent } from "./stream-markup-healing";

type StreamingToolCall = ToolCall & StreamingPartialJsonCarrier;

function cloneToolCall(source: StreamingToolCall): StreamingToolCall {
	const block: StreamingToolCall = { ...source, arguments: source.arguments };
	const partialJson = getStreamingPartialJson(source);
	if (partialJson !== undefined) setStreamingPartialJson(block, partialJson);
	return block;
}

function syncToolCall(target: StreamingToolCall, source: StreamingToolCall): void {
	Object.assign(target, source);
	const partialJson = getStreamingPartialJson(source);
	if (partialJson === undefined) clearStreamingPartialJson(target);
	else setStreamingPartialJson(target, partialJson);
}

/**
 * Wrap a provider stream so leaked reasoning fences are healed into thinking
 * blocks live, for every provider. Returns a new stream that re-projects the
 * inner one; the inner stream is fully consumed.
 */
export function wrapLeakedThinkingStream(inner: AssistantMessageEventStream): AssistantMessageEventStream {
	const out = new AssistantMessageEventStream();
	void (async () => {
		try {
			let projector: LeakedThinkingProjector | undefined;
			for await (const event of inner) {
				switch (event.type) {
					case "start":
						projector = new LeakedThinkingProjector(out, event.partial);
						break;
					case "text_delta": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.text(
							event.contentIndex,
							event.delta,
							block?.type === "text" ? block.textSignature : undefined,
						);
						break;
					}
					case "text_end": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.textEnd(
							event.contentIndex,
							event.content,
							block?.type === "text" ? block.textSignature : undefined,
						);
						break;
					}
					case "thinking_delta": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.thinking(
							event.contentIndex,
							event.delta,
							block?.type === "thinking" ? block.thinkingSignature : undefined,
						);
						break;
					}
					case "thinking_end": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.thinkingEnd(
							event.contentIndex,
							event.content,
							block?.type === "thinking" ? block.thinkingSignature : undefined,
						);
						break;
					}
					case "image_end":
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						projector.image(event.contentIndex, event.content);
						break;
					case "toolcall_start": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.toolStart(event.contentIndex, block?.type === "toolCall" ? block : undefined);
						break;
					}
					case "toolcall_delta": {
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						const block = event.partial.content[event.contentIndex];
						projector.toolDelta(event.contentIndex, event.delta, block?.type === "toolCall" ? block : undefined);
						break;
					}
					case "toolcall_end":
						projector ??= new LeakedThinkingProjector(out, event.partial);
						projector.syncOpaqueBefore(event.partial, event.contentIndex);
						projector.toolEnd(event.contentIndex, event.toolCall);
						break;
					case "done": {
						projector ??= new LeakedThinkingProjector(out, event.message);
						const content = projector.finish(event.message);
						out.push({ type: "done", reason: event.reason, message: { ...event.message, content } });
						return;
					}
					case "error": {
						projector ??= new LeakedThinkingProjector(out, event.error);
						const content = projector.finish(event.error);
						out.push({ type: "error", reason: event.reason, error: { ...event.error, content } });
						return;
					}
					// text_start/thinking_start are ignored: the projector owns
					// block boundaries (matches wrapInbandToolStream).
				}
			}
			// Inner ended via end(result) without a terminal event.
			if (!out.done) {
				const result = await inner.result();
				projector ??= new LeakedThinkingProjector(out, result);
				const content = projector.finish(result);
				out.end({ ...result, content });
			}
		} catch (err) {
			if (!out.done) out.fail(err);
		}
	})();
	return out;
}

type OpenBlock = { index: number; srcIndex: number } | undefined;

/**
 * Re-projects an inner stream's events into `out`, healing leaked reasoning out
 * of the visible text channel while forwarding native thinking and tool calls.
 */
class LeakedThinkingProjector {
	readonly #out: AssistantMessageEventStream;
	readonly #healer = new StreamMarkupHealing({ pattern: "thinking" });
	#partial: AssistantMessage;
	#text: OpenBlock;
	#thinking: OpenBlock;
	/** Visible text bytes already fed for each source content block. */
	#fedTextLengths = new Map<number, number>();
	/** Native thinking bytes already projected for each source content block. */
	#fedThinkingLengths = new Map<number, number>();
	/** Latest source text block feeding the healer, used to tag held-back fragments. */
	#lastTextSourceIndex: number | undefined;
	/** Signatures keyed by source block so held fragments never inherit an adjacent block's signature. */
	#textSignatures = new Map<number, string>();
	/** Forwarded native tool calls, keyed by the inner stream's `contentIndex`. */
	#toolBlocks = new Map<number, { index: number; block: StreamingToolCall; ended: boolean }>();
	/** Projected native thinking blocks, keyed by the inner stream's `contentIndex`. */
	#thinkingBlocks = new Map<number, number>();
	/** Source blocks that already produced projected content. */
	#projectedSources = new Set<number>();
	/** Source slots already inspected for event-less provider-opaque blocks. */
	#nextSourceIndexToInspect = 0;
	/** Native thinking blocks whose projected `thinking_end` awaits the source end event. */
	#pendingThinkingEnds = new Set<number>();

	constructor(out: AssistantMessageEventStream, seed: AssistantMessage) {
		this.#out = out;
		this.#partial = { ...seed, content: [] };
		this.#out.push({ type: "start", partial: this.#partial });
	}
	/**
	 * Forward event-less provider blocks before projecting a later source slot,
	 * so emitted `contentIndex` values remain valid in the terminal message.
	 */
	syncOpaqueBefore(message: AssistantMessage, beforeIndex: number): void {
		const limit = Math.min(beforeIndex, message.content.length);
		while (this.#nextSourceIndexToInspect < limit) {
			const srcIndex = this.#nextSourceIndexToInspect++;
			const block = message.content[srcIndex];
			if (!block || this.#projectedSources.has(srcIndex)) continue;
			switch (block.type) {
				case "text":
				case "thinking":
				case "image":
				case "toolCall":
					break;
				default:
					this.#forwardOpaque(srcIndex, block);
					break;
			}
		}
	}

	/** Feed a visible-text delta through the healer, splitting leaked fences live. */
	text(srcIndex: number, delta: string, signature: string | undefined): void {
		this.#projectedSources.add(srcIndex);
		this.#fedTextLengths.set(srcIndex, (this.#fedTextLengths.get(srcIndex) ?? 0) + delta.length);
		this.#lastTextSourceIndex = srcIndex;
		if (signature !== undefined) this.#textSignatures.set(srcIndex, signature);
		this.#apply(this.#healer.feedEvents(delta), this.#textSignatures.get(srcIndex), srcIndex);
	}

	/** Close a source text block after replaying any terminal-only tail. */
	textEnd(srcIndex: number, content: string, signature: string | undefined): void {
		this.#recoverTextTail(srcIndex, content, signature);
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		this.#lastTextSourceIndex = undefined;
	}

	/** Forward a native thinking delta, preserving its source block identity and signature. */
	thinking(srcIndex: number, delta: string, signature: string | undefined): void {
		if (this.#thinking && this.#thinking.srcIndex !== srcIndex) this.#closeThinking();
		this.#projectedSources.add(srcIndex);
		this.#fedThinkingLengths.set(srcIndex, (this.#fedThinkingLengths.get(srcIndex) ?? 0) + delta.length);
		let index = this.#thinkingBlocks.get(srcIndex);
		if (index === undefined) {
			if (this.#thinking && this.#pendingThinkingEnds.has(this.#thinking.index)) this.#closeThinking();
			index = this.#openThinking(srcIndex);
			this.#thinkingBlocks.set(srcIndex, index);
			this.#pendingThinkingEnds.add(index);
		}
		const block = this.#partial.content[index] as ThinkingContent;
		block.thinking += delta;
		if (signature !== undefined) block.thinkingSignature = signature;
		this.#out.push({ type: "thinking_delta", contentIndex: index, delta, partial: this.#partial });
	}

	/**
	 * Finalize a native thinking block by source identity. Its projected end is
	 * deferred until this event so stream consumers observe the completed
	 * signature before the block closes, even when later blocks started first.
	 */
	thinkingEnd(srcIndex: number, content: string, signature: string | undefined): void {
		const index = this.#thinkingBlocks.get(srcIndex);
		if (index === undefined) {
			this.#projectNativeThinking(srcIndex, content, signature);
			return;
		}
		this.#recoverThinkingTail(srcIndex, content, signature);
		if (signature !== undefined) {
			(this.#partial.content[index] as ThinkingContent).thinkingSignature = signature;
		}
		if (!this.#pendingThinkingEnds.delete(index)) return;
		if (this.#thinking?.index === index) this.#thinking = undefined;
		this.#emitThinkingEnd(index);
	}

	/**
	 * Project a completed native thinking block whose deltas never reached the
	 * wrapper. Releases held-back text first so source ordering survives.
	 */
	#projectNativeThinking(srcIndex: number, thinking: string, signature: string | undefined): void {
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		const block: ThinkingContent =
			signature === undefined
				? { type: "thinking", thinking }
				: { type: "thinking", thinking, thinkingSignature: signature };
		const index = this.#pushBlock(srcIndex, block);
		this.#thinkingBlocks.set(srcIndex, index);
		this.#fedThinkingLengths.set(srcIndex, thinking.length);
		this.#out.push({ type: "thinking_start", contentIndex: index, partial: this.#partial });
		this.#emitThinkingEnd(index);
	}

	/** Forward a completed native image after releasing held text. */
	image(srcIndex: number, content: ImageContent): void {
		if (this.#projectedSources.has(srcIndex)) return;
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		const index = this.#pushBlock(srcIndex, content);
		this.#out.push({
			type: "image_end",
			contentIndex: index,
			content,
			partial: this.#partial,
		});
	}

	/** Forward a native tool call's start, releasing any held-back text first. */
	toolStart(srcIndex: number, source: StreamingToolCall | undefined): void {
		if (!source || this.#toolBlocks.has(srcIndex)) return;
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		const block = cloneToolCall(source);
		const index = this.#pushBlock(srcIndex, block);
		this.#toolBlocks.set(srcIndex, { index, block, ended: false });
		this.#out.push({ type: "toolcall_start", contentIndex: index, partial: this.#partial });
	}

	toolDelta(srcIndex: number, delta: string, source: StreamingToolCall | undefined): void {
		let entry = this.#toolBlocks.get(srcIndex);
		if (!entry && source) {
			this.toolStart(srcIndex, source);
			entry = this.#toolBlocks.get(srcIndex);
		}
		if (!entry || entry.ended) return;
		if (source) syncToolCall(entry.block, source);
		this.#out.push({ type: "toolcall_delta", contentIndex: entry.index, delta, partial: this.#partial });
	}

	toolEnd(srcIndex: number, toolCall: ToolCall): void {
		const entry = this.#toolBlocks.get(srcIndex);
		if (entry) {
			syncToolCall(entry.block, toolCall);
			if (entry.ended) return;
			entry.ended = true;
			this.#out.push({
				type: "toolcall_end",
				contentIndex: entry.index,
				toolCall: entry.block,
				partial: this.#partial,
			});
			return;
		}
		// `end` without a matching `start` — release held text, then forward whole.
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		const block = cloneToolCall(toolCall);
		const index = this.#pushBlock(srcIndex, block);
		this.#toolBlocks.set(srcIndex, { index, block, ended: true });
		this.#out.push({ type: "toolcall_start", contentIndex: index, partial: this.#partial });
		this.#out.push({ type: "toolcall_end", contentIndex: index, toolCall: block, partial: this.#partial });
	}

	/**
	 * Finalize every source block while preserving the live projected array and
	 * its emitted `contentIndex` values.
	 */
	finish(message: AssistantMessage): AssistantMessage["content"] {
		for (let srcIndex = 0; srcIndex < message.content.length; srcIndex++) {
			const block = message.content[srcIndex];
			if (!block) continue;
			switch (block.type) {
				case "text":
					this.#recoverTextTail(srcIndex, block.text, block.textSignature);
					this.#flushHealer();
					this.#closeText();
					this.#closeThinking();
					this.#lastTextSourceIndex = undefined;
					break;
				case "thinking":
					if (!this.#thinkingBlocks.has(srcIndex)) {
						this.#projectNativeThinking(srcIndex, block.thinking, block.thinkingSignature);
					} else {
						this.thinkingEnd(srcIndex, block.thinking, block.thinkingSignature);
					}
					break;
				case "image":
					this.image(srcIndex, block);
					break;
				case "toolCall":
					this.toolEnd(srcIndex, block);
					break;
				default:
					this.#forwardOpaque(srcIndex, block);
					break;
			}
		}

		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		return this.#partial.content;
	}

	#recoverTextTail(srcIndex: number, content: string, signature: string | undefined): void {
		if (signature !== undefined) this.#textSignatures.set(srcIndex, signature);
		const fed = this.#fedTextLengths.get(srcIndex) ?? 0;
		if (content.length > fed) this.text(srcIndex, content.slice(fed), signature);
		else this.#projectedSources.add(srcIndex);
	}

	#recoverThinkingTail(srcIndex: number, content: string, signature: string | undefined): void {
		const fed = this.#fedThinkingLengths.get(srcIndex) ?? 0;
		if (content.length > fed) this.thinking(srcIndex, content.slice(fed), signature);
	}

	#forwardOpaque(srcIndex: number, block: AssistantMessage["content"][number]): void {
		if (this.#projectedSources.has(srcIndex)) return;
		this.#flushHealer();
		this.#closeText();
		this.#closeThinking();
		this.#pushBlock(srcIndex, block);
	}

	#pushBlock(srcIndex: number, block: AssistantMessage["content"][number]): number {
		this.#partial.content.push(block);
		this.#projectedSources.add(srcIndex);
		return this.#partial.content.length - 1;
	}

	#flushHealer(): void {
		if (this.#lastTextSourceIndex === undefined) return;
		const srcIndex = this.#lastTextSourceIndex;
		const signature = this.#textSignatures.get(srcIndex);
		this.#apply(this.#healer.flushEvents(), signature, srcIndex);
		if (signature !== undefined && this.#text?.srcIndex === srcIndex) {
			(this.#partial.content[this.#text.index] as TextContent).textSignature = signature;
		}
	}

	#apply(events: readonly StreamMarkupHealingEvent[], signature: string | undefined, srcIndex: number): void {
		for (const event of events) {
			if (event.type === "text") this.#emitText(srcIndex, event.text, signature);
			else if (event.type === "thinking") this.#emitHealedThinking(srcIndex, event.thinking);
		}
	}

	#emitText(srcIndex: number, text: string, signature: string | undefined): void {
		if (text.length === 0) return;
		this.#closeThinking();
		if (this.#text?.srcIndex !== srcIndex) this.#closeText();
		if (!this.#text) {
			const block: TextContent =
				signature === undefined ? { type: "text", text: "" } : { type: "text", text: "", textSignature: signature };
			this.#text = { index: this.#pushBlock(srcIndex, block), srcIndex };
			this.#out.push({ type: "text_start", contentIndex: this.#text.index, partial: this.#partial });
		} else if (signature !== undefined) {
			(this.#partial.content[this.#text.index] as TextContent).textSignature = signature;
		}
		const block = this.#partial.content[this.#text.index] as TextContent;
		block.text += text;
		this.#out.push({ type: "text_delta", contentIndex: this.#text.index, delta: text, partial: this.#partial });
	}

	/** Healed (leaked) thinking carries no signature, matching the source fence. */
	#emitHealedThinking(srcIndex: number, text: string): void {
		if (text.length === 0) return;
		const index = this.#openThinking(srcIndex);
		const block = this.#partial.content[index] as ThinkingContent;
		block.thinking += text;
		this.#out.push({ type: "thinking_delta", contentIndex: index, delta: text, partial: this.#partial });
	}

	#openThinking(srcIndex: number): number {
		this.#closeText();
		if (this.#thinking?.srcIndex !== srcIndex) this.#closeThinking();
		if (!this.#thinking) {
			this.#thinking = { index: this.#pushBlock(srcIndex, { type: "thinking", thinking: "" }), srcIndex };
			this.#out.push({ type: "thinking_start", contentIndex: this.#thinking.index, partial: this.#partial });
		}
		return this.#thinking.index;
	}

	#closeText(): void {
		if (!this.#text) return;
		const block = this.#partial.content[this.#text.index] as TextContent;
		this.#out.push({ type: "text_end", contentIndex: this.#text.index, content: block.text, partial: this.#partial });
		this.#text = undefined;
	}

	#closeThinking(): void {
		if (!this.#thinking) return;
		const index = this.#thinking.index;
		this.#thinking = undefined;
		if (this.#pendingThinkingEnds.has(index)) return;
		this.#emitThinkingEnd(index);
	}

	#emitThinkingEnd(index: number): void {
		const block = this.#partial.content[index] as ThinkingContent;
		this.#out.push({
			type: "thinking_end",
			contentIndex: index,
			content: block.thinking,
			partial: this.#partial,
		});
	}
}
