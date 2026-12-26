import { useCallback, useEffect, useRef, useState } from 'react'
import * as api from './api'
import './App.css'

const SUGGESTIONS = ['What is in the picture?', 'What color is it?', 'Where was this taken?']

export default function App() {
  const [current, setCurrent] = useState(null) // { file, preview, record }
  const [answers, setAnswers] = useState([])
  const [question, setQuestion] = useState('')
  const [library, setLibrary] = useState([])
  const [results, setResults] = useState(null) // { label, items }
  const [query, setQuery] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef(null)
  const viewer = useRef(null)

  const run = useCallback(async (label, task) => {
    setBusy(label)
    setError('')
    try {
      await task()
    } catch (problem) {
      setError(problem.message)
    } finally {
      setBusy('')
    }
  }, [])

  const refresh = useCallback(async () => setLibrary(await api.listImages()), [])

  useEffect(() => {
    api.listImages().then(setLibrary, (problem) => setError(problem.message))
  }, [])

  // Free the previous preview's memory when it is replaced.
  const preview = current?.preview
  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview])

  const show = (file, record = null) => {
    setCurrent({ file, record, preview: URL.createObjectURL(file) })
    setAnswers([])
    setQuestion('')
  }

  const upload = (file) => {
    if (!file || busy) return
    show(file)
    run('caption', async () => {
      const record = await api.captionImage(file)
      setCurrent((now) => (now?.file === file ? { ...now, record } : now))
      setResults(null)
      await refresh()
    })
  }

  const open = (record) =>
    run('open', async () => {
      show(await api.imageAsFile(record), record)
      viewer.current?.scrollIntoView({ block: 'start', behavior: 'smooth' })
    })

  const ask = (text) => {
    const asked = text.trim()
    if (!asked || !current || busy) return
    setQuestion('')
    run('ask', async () => {
      const { answer } = await api.askQuestion(current.file, asked)
      setAnswers((all) => [...all, { question: asked, answer }])
    })
  }

  const similar = () =>
    run('search', async () => {
      const { matches } = await api.findSimilar(current.file, current.record?.id)
      setResults({ label: 'Most similar to this image', items: matches })
    })

  const search = (event) => {
    event.preventDefault()
    if (!query.trim()) return setResults(null)
    run('search', async () => {
      const { matches } = await api.searchText(query.trim())
      setResults({ label: `Closest to “${query.trim()}”`, items: matches })
    })
  }

  const remove = (record) =>
    run('delete', async () => {
      await api.deleteImage(record.id)
      setResults((now) => now && { ...now, items: now.items.filter((i) => i.id !== record.id) })
      if (current?.record?.id === record.id) setCurrent(null)
      await refresh()
    })

  const shown = results ? results.items : library

  return (
    <div
      className="page"
      onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
      onDragLeave={(event) => event.currentTarget === event.target && setDragging(false)}
      onDrop={(event) => { event.preventDefault(); setDragging(false); upload(event.dataTransfer.files[0]) }}
    >
      <header>
        <h1>VisionQA</h1>
        <button className="primary" onClick={() => fileInput.current.click()} disabled={!!busy}>
          Upload an image
        </button>
        <input
          ref={fileInput} type="file" accept="image/*" hidden
          onChange={(event) => { upload(event.target.files[0]); event.target.value = '' }}
        />
      </header>

      {error && <p className="error" role="alert">{error}</p>}

      <main ref={viewer} className={current ? 'viewer' : ''}>
        {current ? (
          <>
            <figure>
              <img src={current.preview} alt={current.record?.caption || 'Your image'} />
            </figure>
            <section className="talk" aria-live="polite">
              <h2 className={current.record ? 'caption' : 'caption waiting'}>
                {current.record?.caption || (busy === 'caption' ? 'Looking at your image…' : 'No caption')}
              </h2>
              {busy === 'caption' && (
                <p className="hint">The first image takes longer while the models load.</p>
              )}

              <dl>
                {answers.map((item, index) => (
                  <div key={index}>
                    <dt>{item.question}</dt>
                    <dd>{item.answer}</dd>
                  </div>
                ))}
              </dl>

              <form onSubmit={(event) => { event.preventDefault(); ask(question) }}>
                <input
                  value={question} onChange={(event) => setQuestion(event.target.value)}
                  placeholder="Ask about this image" aria-label="Your question" maxLength={300}
                />
                <button className="primary" disabled={!!busy || !question.trim()}>
                  {busy === 'ask' ? 'Thinking…' : 'Ask'}
                </button>
              </form>
              {!answers.length && (
                <div className="suggestions">
                  {SUGGESTIONS.map((text) => (
                    <button key={text} onClick={() => ask(text)} disabled={!!busy}>{text}</button>
                  ))}
                </div>
              )}
              <button className="quiet" onClick={similar} disabled={!!busy}>Find similar images</button>
            </section>
          </>
        ) : (
          <button className={dragging ? 'drop over' : 'drop'} onClick={() => fileInput.current.click()}>
            <strong>Drop an image here, or choose one</strong>
            <span>You get a caption, can ask questions about it, and can find it later by describing it.</span>
          </button>
        )}
      </main>

      <section className="library">
        <div className="library-head">
          <h2>{results ? results.label : 'Library'}</h2>
          <form onSubmit={search} role="search">
            <input
              type="search" value={query} onChange={(event) => setQuery(event.target.value)}
              placeholder="Describe what you’re looking for" aria-label="Search the library"
            />
            <button disabled={!!busy}>Search</button>
            {results && (
              <button type="button" onClick={() => { setResults(null); setQuery('') }}>Show all</button>
            )}
          </form>
        </div>

        {shown.length ? (
          <ul>
            {shown.map((record) => (
              <li key={record.id}>
                <button className="thumb" onClick={() => open(record)} disabled={!!busy}>
                  <img src={record.url} alt="" loading="lazy" />
                  <span>{record.caption}</span>
                </button>
                <div className="meta">
                  {record.similarity !== undefined && <span>{record.similarity.toFixed(2)} match</span>}
                  <button onClick={() => remove(record)} disabled={!!busy} aria-label={`Delete ${record.caption}`}>
                    Delete
                  </button>
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <p className="hint">
            {results ? 'Nothing in the library to compare with yet.' : 'Images you upload appear here, ready to search.'}
          </p>
        )}
      </section>
    </div>
  )
}
