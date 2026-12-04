import { request } from './client'
import { moduleMeta } from '@/data/modules'
import type { ActionResult, EntryRow, OverviewResult, PageResult } from '@/data/types'

export { moduleMeta }

export async function listEntries(
  key: string,
  filters: Record<string, string> = {},
): Promise<PageResult> {
  const query = new URLSearchParams(filters)
  query.set('size', '200')
  const items: EntryRow[] = []
  for (let page = 1; ; page++) {
    query.set('page', String(page))
    const response = await request(`/api/${key}?${query}`)
    if (!response.ok) throw new Error('业务数据读取失败')
    const result: PageResult = await response.json()
    items.push(...result.items)
    if (!result.items.length || items.length >= result.total) {
      return { ...result, items, total: items.length }
    }
  }
}

export async function createEntry(
  key: string,
  values: Record<string, string>,
): Promise<ActionResult> {
  const response = await request(`/api/${key}`, {
    method: 'POST',
    body: JSON.stringify({ values }),
  })
  return await response.json()
}

export async function runAction(
  key: string,
  id: number,
  action: string,
): Promise<ActionResult> {
  const response = await request(`/api/${key}/${id}/actions`, {
    method: 'POST',
    body: JSON.stringify({ action }),
  })
  return await response.json()
}

export async function downloadEntries(
  key: string,
  filters: Record<string, string> = {},
): Promise<void> {
  const query = new URLSearchParams(filters).toString()
  const response = await request(`/api/${key}/export?${query}`)
  if (!response.ok) throw new Error('业务数据导出失败')
  const url = URL.createObjectURL(await response.blob())
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `${key}.csv`
  document.body.appendChild(anchor)
  anchor.click()
  document.body.removeChild(anchor)
  URL.revokeObjectURL(url)
}

export async function loadOverview(): Promise<OverviewResult> {
  const response = await request('/api/overview')
  if (!response.ok) throw new Error('运营概览读取失败')
  return await response.json()
}

// ---- 案例取用凭据与证据溯源 ----

export type CaseSelection = {
  source_type: string
  source_id: number
  相似度分值?: string
}

/** 按咨询文本匹配候选案例（撤回案例不参与，排序在刷新前后保持稳定）。 */
export async function matchSimilarCases(text: string, topK = 5) {
  const response = await request('/api/feature/similar-cases/match', {
    method: 'POST',
    body: JSON.stringify({ text, top_k: topK }),
  })
  if (!response.ok) throw new Error('相似案例匹配失败')
  return await response.json()
}

/** 选中确切参考记录并登记案例取用凭据，冻结当时分类与匹配分数。 */
export async function issueCaseCredential(
  selection: CaseSelection,
  options: { 负责人?: string; 幂等令牌?: string; 关联咨询?: string } = {},
) {
  const response = await request('/api/feature/case-credentials', {
    method: 'POST',
    body: JSON.stringify({
      ...selection,
      负责人: options.负责人 ?? '',
      幂等令牌: options.幂等令牌 ?? '',
      关联咨询: options.关联咨询 ?? '',
    }),
  })
  const payload = await response.json()
  if (!response.ok) throw new Error(payload.detail ?? '案例取用凭据登记失败')
  return payload
}

/** 凭据入口：打开低置信复核，查出最初选择与实际采用来源。 */
export async function fetchReviewBundleByCredential(credentialId: number) {
  const response = await request(`/api/feature/reviews/by-credential/${credentialId}`)
  if (!response.ok) throw new Error('复核证据查询失败')
  return await response.json()
}

/** 复核入口：经复核记录反查同一套证据来历。 */
export async function fetchReviewEvidence(reviewId: number) {
  const response = await request(`/api/feature/reviews/${reviewId}/evidence`)
  if (!response.ok) throw new Error('复核证据查询失败')
  return await response.json()
}

/** 未完成判断的旧咨询重新核对候选，同时保留原证据来历。 */
export async function fetchRecheckCandidates(inquiryId: number) {
  const response = await request(`/api/feature/inquiries/${inquiryId}/recheck-candidates`)
  if (!response.ok) throw new Error('重新核对候选失败')
  return await response.json()
}

/** 一站式登记咨询并自动预测，可携带选中案例与幂等令牌。 */
export async function registerInquiryWithPredict(
  values: Record<string, string>,
  options: { selectedCase?: CaseSelection; requestToken?: string } = {},
) {
  const response = await request('/api/feature/inquiry-with-predict', {
    method: 'POST',
    body: JSON.stringify({
      ...values,
      选中案例: options.selectedCase ?? null,
      幂等令牌: options.requestToken ?? '',
    }),
  })
  const payload = await response.json()
  if (!response.ok) throw new Error(payload.detail ?? '咨询登记失败')
  return payload
}
