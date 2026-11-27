import React from 'react';
import { BookOpen, Bot, ExternalLink, Info, LifeBuoy, MessageCircleHeart } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { GuidanceRetrieval } from '../types';

interface AIAdvicePanelProps {
  advice: string;
  rag?: GuidanceRetrieval;
}

const guidanceModes = {
  generated: { label: 'AI-assisted guidance', icon: Bot },
  local: { label: 'Knowledge library', icon: BookOpen },
  crisis: { label: 'Human support', icon: LifeBuoy },
  unavailable: { label: 'Guidance unavailable', icon: Info },
};

function sourceUrl(value: string | null | undefined): string | null {
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === 'https:' && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
}

export const AIAdvicePanel: React.FC<AIAdvicePanelProps> = ({ advice, rag }) => {
  const headingId = React.useId();
  const sourcesHeadingId = React.useId();
  const sources = (rag?.sources ?? []).filter(
    (source, index, entries) => /^S[1-9]\d*$/.test(source.id)
      && entries.findIndex((entry) => entry.id === source.id) === index,
  );
  const sourceAnchors = new Set(sources.map((source) => `#rag-source-${source.id}`));
  const sourceUrls = new Set(sources.map((source) => sourceUrl(source.url)).filter(Boolean));
  const mode = rag?.mode ?? (advice ? undefined : 'unavailable');
  const badge = mode ? guidanceModes[mode] : { label: 'Supportive guidance', icon: MessageCircleHeart };
  const BadgeIcon = badge.icon;
  let contextNote: string | undefined;
  if (mode === 'local') {
    contextNote = sources.length
      ? 'Selected summaries from the knowledge library, matched to your check-in.'
      : 'Library guidance is shown without supporting source details.';
    if (rag?.generation_reason === 'provider_unavailable' || rag?.generation_reason === 'invalid_generation') {
      contextNote = 'AI-assisted guidance is temporarily unavailable. Showing condition information and recommendations from the knowledge library.';
    }
  } else if (mode === 'generated') {
    contextNote = sources.length
      ? 'AI-assisted guidance. Review the supporting library summaries below.'
      : 'AI-assisted guidance; supporting sources were not provided.';
  } else if (mode === 'crisis') {
    contextNote = 'Guidance for reaching immediate human support.';
  }
  if (rag?.context_matched === false && (mode === 'local' || mode === 'generated')) {
    contextNote = 'General information for this screening category. The library did not cover your specific concern.';
  }

  return (
    <section className="panel-card panel-advice" aria-labelledby={headingId}>
      <div className="panel-header">
        <h4 id={headingId}><MessageCircleHeart size={18} aria-hidden="true" /> Supportive guidance</h4>
        <span className="panel-badge">
          <BadgeIcon size={13} aria-hidden="true" /> {badge.label}
        </span>
      </div>

      {contextNote && <p className="guidance-context">{contextNote}</p>}

      <div className="ai-chat-bubble">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          skipHtml
          components={{
            a: ({ href, children }) => {
              if (href && sourceAnchors.has(href)) {
                return <a href={href} className="guidance-citation" aria-label={`View source ${href.slice('#rag-source-'.length)}`}>{children}</a>;
              }
              const url = sourceUrl(href);
              return url && sourceUrls.has(url)
                ? <a href={url} target="_blank" rel="noopener noreferrer">{children}<span className="sr-only"> (opens in a new tab)</span></a>
                : <span>{children}</span>;
            },
            img: () => null,
          }}
        >
          {advice || 'Guidance is currently unavailable.'}
        </ReactMarkdown>
      </div>

      {sources.length > 0 && (
        <section className="guidance-sources" aria-labelledby={sourcesHeadingId}>
          <div className="guidance-sources-heading">
            <h5 id={sourcesHeadingId}><BookOpen size={15} aria-hidden="true" /> Sources for this guidance</h5>
            <span>{sources.length} {sources.length === 1 ? 'source' : 'sources'}</span>
          </div>
          <p className="guidance-source-note">These are library summaries, not verbatim quotations from the original publishers.</p>
          <ol className="guidance-source-list">
            {sources.map((source) => {
              const url = sourceUrl(source.url);
              return (
                <li id={`rag-source-${source.id}`} key={source.id} tabIndex={-1} className="guidance-source">
                  <span className="guidance-source-id">{source.id}</span>
                  <div className="guidance-source-content">
                    {url ? (
                      <a className="guidance-source-title" href={url} target="_blank" rel="noopener noreferrer">
                        {source.title || 'Knowledge library source'} <ExternalLink size={12} aria-hidden="true" />
                        <span className="sr-only"> (opens in a new tab)</span>
                      </a>
                    ) : <span className="guidance-source-title">{source.title || 'Knowledge library source'}</span>}
                    {source.organization && <p className="guidance-source-organization">{source.organization}</p>}
                    {(source.section || source.excerpt) && (
                      <details className="guidance-source-details">
                        <summary>Read library summary<span className="sr-only"> for source {source.id}</span></summary>
                        {source.section && <h6>{source.section}</h6>}
                        {source.excerpt && <p>{source.excerpt}</p>}
                      </details>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        </section>
      )}
    </section>
  );
};
