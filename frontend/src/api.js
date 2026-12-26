async function request(path, options) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error("Can't reach the VisionQA server. Is it running?")
  }
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(
      typeof data?.detail === 'string' ? data.detail : `Something went wrong (${response.status}).`,
    )
  }
  return data
}

const form = (fields) => {
  const body = new FormData()
  for (const [key, value] of Object.entries(fields)) body.append(key, value)
  return { method: 'POST', body }
}

export const captionImage = (image) => request('/caption', form({ image }))
export const askQuestion = (image, question) => request('/ask', form({ image, question }))
export const findSimilar = (image, excludeId) =>
  request('/search', form({ image, top_k: 8, ...(excludeId ? { exclude_id: excludeId } : {}) }))
export const searchText = (q) => request(`/search/text?${new URLSearchParams({ q })}`)
export const listImages = () => request('/images')
export const deleteImage = (id) => request(`/images/${id}`, { method: 'DELETE' })

export async function imageAsFile(record) {
  const response = await fetch(record.url)
  if (!response.ok) throw new Error('That image is no longer in the library.')
  return new File([await response.blob()], record.filename, { type: 'image/jpeg' })
}
