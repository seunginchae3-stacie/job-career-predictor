import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from collections import Counter
from kiwipiepy import Kiwi

# ==========================================
# 0. 페이지 기본 설정 & 모델/Kiwi 캐시 로딩
# ==========================================
st.set_page_config(
    page_title="데이터 직군 취준생 맞춤 분석·예측기",
    page_icon="🎯",
    layout="wide"
)

# 같은 스킬인데 표기가 다른 것들을 하나로 묶는 표 (예: 'PowerBI', '파워BI' -> 'Power BI')
# 노트북 전처리에서 못 잡은 표기 흔들림을 앱에서 한 번 더 정리함
SKILL_ALIAS = {
    'PowerBI': 'Power BI', 'powerbi': 'Power BI', '파워BI': 'Power BI',
    '스파크': 'Spark',
    '판다스': 'Pandas',
    'Large': 'LLM', 'Language': 'LLM', 'Model': 'LLM',  # 'Large Language Model'이 쪼개진 것
}

def norm_skill(s):
    return SKILL_ALIAS.get(s, s)

@st.cache_resource
def load_bundle():
    bundle = joblib.load("career_bundle.pkl")
    df = bundle['df_master'].copy()
    # skill_list 표기 통일 + 중복 제거 (순서 유지)
    df['skill_list'] = df['skill_list'].apply(lambda req: list(dict.fromkeys(norm_skill(s) for s in req)))
    bundle['df_master'] = df
    bundle['all_skills_clean'] = sorted({norm_skill(s) for s in bundle['all_skills']})
    return bundle

@st.cache_resource
def load_kiwi():
    kiwi = Kiwi()
    for word in ['의사결정', '고객세분화', '대시보드', '데이터마트', '머신러닝', '재구매', '자동화']:
        kiwi.add_user_word(word, 'NNG')
    return kiwi

bundle = load_bundle()
kiwi = load_kiwi()

df_master = bundle['df_master']
salary_model = bundle['salary_model']
salary_mae = bundle['salary_mae']
salary_cols = bundle['salary_cols']
comp_model = bundle['comp_model']
comp_mae = bundle['comp_mae']
comp_cols = bundle['comp_cols']
comp_low = bundle['comp_low']
comp_high = bundle['comp_high']
job_model = bundle['job_model']
job_skill_cols = bundle['job_skill_cols']
all_skills = bundle['all_skills_clean']

EDU_ALLOW = {
    '고졸': ['학력무관', '무관', 'Unknown'],
    '전문학사': ['전문학사', '학력무관', '무관', 'Unknown'],
    '학사': ['학사', '학사이상', '전문학사', '학력무관', '무관', 'Unknown'],
    '석사': ['석사', '학사', '학사이상', '전문학사', '학력무관', '무관', 'Unknown'],
    '박사': ['박사', '석사', '학사', '학사이상', '전문학사', '학력무관', '무관', 'Unknown'],
}

DEFAULT_STOPWORDS = {
    '데이터', '분석', '업무', '기반', '수행', '지원', '경험', '우대',
    '관련', '능력', '역량', '활용', '작성', '구축', '제안', '협업',
    '부서', '현업', '이해', '관리', '개선', '문제', '해결', '신규', '반복', '평가', '중요', '가능'
}

# 색상: 보유 / 미보유 두 가지만 쓰고, 나머지는 회색으로 통일
C_HAVE = '#2a9d8f'
C_MISS = '#e76f51'
C_BASE = '#8d99ae'


# ==========================================
# 공통 함수
# ==========================================
def skill_vector(skills, cols, prefix=''):
    """보유 스킬을 모델 입력용 0/1 벡터로. 표기가 다른 같은 스킬 열(예: Power BI, powerbi)도 함께 1로 켬"""
    vec = pd.DataFrame(0.0, index=[0], columns=cols)
    for c in cols:
        if prefix and not c.startswith(prefix):
            continue
        if norm_skill(c[len(prefix):]) in skills:
            vec[c] = 1.0
    return vec

def predict_salary(skills, job, ind, size, region, education, years, emp, remote):
    row = skill_vector(skills, salary_cols, prefix='skill_')
    row['required_years'] = years
    for col, val in [('job', job), ('industry', ind), ('region', region), ('education', education),
                     ('employment_type', emp), ('remote_type', remote), ('company_size', size)]:
        if f"{col}_{val}" in salary_cols:
            row[f"{col}_{val}"] = 1.0
    return float(salary_model.predict(row)[0])

def predict_comp(salary, welfare, job, ind, size, region, education, years, emp, remote):
    row = pd.DataFrame(0.0, index=[0], columns=comp_cols)
    row['required_years'] = years
    row['salary'] = salary
    row['welfare_score'] = welfare
    for col, val in [('job', job), ('industry', ind), ('region', region), ('education', education),
                     ('employment_type', emp), ('remote_type', remote), ('company_size', size)]:
        if f"{col}_{val}" in comp_cols:
            row[f"{col}_{val}"] = 1.0
    return max(1.0, float(comp_model.predict(row)[0]))

def match_rate(req, skills):
    return round(len(skills & set(req)) / len(req) * 100, 1) if len(req) > 0 else 0.0

def extract_nouns(text, stopwords):
    return [t.form for t in kiwi.tokenize(text)
            if t.tag in ('NNG', 'NNP', 'SL') and len(t.form) > 1 and t.form not in stopwords]

@st.cache_data(show_spinner="공고 본문을 형태소 분석하는 중...")
def keyword_counts(posting_ids, stopwords):
    """공고 묶음의 명사 빈도 + '몇 개 공고에 등장했는지'(문서 빈도)를 함께 계산 (같은 조건이면 캐시 재사용)"""
    texts = df_master.set_index('posting_id').loc[list(posting_ids), 'desc_clean'].astype(str)
    freq, doc_freq = Counter(), Counter()
    for t in texts:
        nouns = extract_nouns(t, set(stopwords))
        freq.update(nouns)
        doc_freq.update(set(nouns))
    return freq, doc_freq, len(texts)


# ==========================================
# 1. 왼쪽 사이드바: 취준생 개인 프로필 & 중요도 입력
# ==========================================
st.sidebar.title("👤 내 스펙 & 희망 조건")

with st.sidebar.expander("1) 기본 스펙", expanded=True):
    education = st.selectbox("최종 학력", ['고졸', '전문학사', '학사', '석사', '박사'], index=2)
    required_years = st.slider("보유 경력 (신입 = 0년)", min_value=0, max_value=10, value=0)
    default_skills = [s for s in ['Python', 'SQL', 'Excel'] if s in all_skills]
    my_skills_list = st.multiselect("현재 보유 스킬", options=all_skills, default=default_skills)
    my_skills = set(my_skills_list)

all_jobs = sorted(df_master['job'].unique())
all_inds = sorted(df_master['industry'].unique())
all_sizes = ['대기업', '중견기업', '스타트업', '중소기업']
all_regions = sorted(df_master['region'].unique())

with st.sidebar.expander("2) 희망 채용 조건", expanded=True):
    pref_jobs = st.multiselect(
        "희망 직무 (첫 번째가 대표 예측 기준)",
        options=all_jobs,
        default=[j for j in ['마케팅 데이터 분석가', 'CRM 데이터 분석가', '데이터 분석가'] if j in all_jobs]
    )
    pref_inds = st.multiselect(
        "희망 산업 (첫 번째가 대표 예측 기준)",
        options=all_inds,
        default=[i for i in ['IT서비스', '이커머스', '콘텐츠'] if i in all_inds]
    )
    pref_sizes = st.multiselect("희망 기업 규모", options=all_sizes, default=['대기업', '중견기업', '스타트업'])
    region = st.selectbox("희망 근무 지역", options=all_regions,
                          index=all_regions.index('서울') if '서울' in all_regions else 0)
    emp_opts = sorted(df_master['employment_type'].unique())
    employment_type = st.selectbox("희망 고용 형태", options=emp_opts,
                                   index=emp_opts.index('정규직') if '정규직' in emp_opts else 0)
    remote_type = st.selectbox("희망 근무 형태", options=sorted(df_master['remote_type'].unique()))
    target_welfare = st.slider("희망 복지 평점 (경쟁률 예측용)", 2.5, 5.0, 4.0, 0.1)

with st.sidebar.expander("3) 나만의 공고 추천 가중치", expanded=False):
    st.caption("중요하지 않은 항목은 0으로 내려도 됩니다. 합계는 자동으로 100%로 환산돼요.")
    w_skill = st.slider("보유 스킬 매칭률", 0, 100, 40, 5)
    w_pref = st.slider("희망 직무·산업·규모 부합도", 0, 100, 35, 5)
    w_welfare = st.slider("복지 점수", 0, 100, 15, 5)
    w_salary = st.slider("연봉 수준", 0, 100, 10, 5)

st.sidebar.divider()
st.sidebar.caption("ℹ️ 실습용 가상 채용공고 2,000건 기반 데모입니다. 실제 채용 정보가 아닙니다.")


# ==========================================
# 2. 실시간 ML 예측 계산
# ==========================================
user_sk_vec = skill_vector(my_skills, job_skill_cols)
job_probs = pd.Series(job_model.predict_proba(user_sk_vec)[0], index=job_model.classes_).sort_values(ascending=False)
top5_jobs = (job_probs.head(5) * 100).round(1)

main_job = pref_jobs[0] if pref_jobs else job_probs.index[0]
main_ind = pref_inds[0] if pref_inds else all_inds[0]
main_size = pref_sizes[0] if pref_sizes else all_sizes[0]
ctx = dict(job=main_job, ind=main_ind, size=main_size, region=region, education=education,
           years=required_years, emp=employment_type, remote=remote_type)

pred_sal = predict_salary(my_skills, **ctx)
pred_comp = predict_comp(pred_sal, target_welfare, **ctx)
if pred_comp <= comp_low:
    comp_grade = "여유 (낮음)"
elif pred_comp >= comp_high:
    comp_grade = "치열 (높음)"
else:
    comp_grade = "보통"


# ==========================================
# 3. 동적 필터링 & 개인화 가중치 점수 계산
# ==========================================
allow_edu = EDU_ALLOW.get(education, EDU_ALLOW['학사'])
if required_years == 0:
    exp_mask = df_master['experience'].isin(['신입', '신입/경력', '경력무관', '무관', 'Unknown'])
else:
    exp_mask = (df_master['required_years'] <= required_years) & (df_master['experience'] != '신입')

elig = df_master[df_master['education'].isin(allow_edu) & exp_mask].copy()


# ==========================================
# 4. 메인 대시보드 UI 출력
# ==========================================
st.title("🎯 데이터 직군 취준생 맞춤 분석 · 예측 대시보드")
st.caption(f"예측 기준 조건: **{main_job}** · **{main_ind}** · **{main_size}** · **{region}** · "
           f"**{education} / 경력 {required_years}년**")

with st.expander("📖 이 앱은 무엇인가요? (처음이라면 펼쳐 보세요)"):
    st.markdown(f"""
**만든 이유**: 채용공고 텍스트 분석 실습을 하다가, "내 스펙과 희망 조건을 넣으면 어떤 공고가 맞고 무엇을 더 준비해야 하는지"를
바로 보여 주는 도구가 있으면 좋겠다고 생각해서 만들었습니다.

**사용법**: 왼쪽에서 내 스펙과 희망 조건을 고르면 아래 지표와 세 개의 탭이 실시간으로 바뀝니다.

| 탭 | 알 수 있는 것 |
|---|---|
| 📊 역량 갭 | 희망 직무 공고가 요구하는 스킬 중 내가 가진 것 / 없는 것, 스킬을 추가하면 무엇이 달라지는지 |
| 🏆 추천 공고 | 내가 정한 가중치로 계산한 공고 순위와 공고별 부족 스킬 |
| 📝 키워드 | 희망 직무 공고 본문에 특히 자주 나오는 단어, 내 자소서가 그 단어를 얼마나 담고 있는지 |

**데이터와 모델**
- 데이터: 실습용 **가상** 데이터 분석 직군 채용공고 {len(df_master):,}건 (중복 제거, 결측 처리, 연봉·지역·스킬 표기 통일 후 사용)
- 예상 연봉: Ridge 회귀, 평균 오차(MAE) 약 **±{salary_mae:,.0f}만원**
- 예상 경쟁률: Ridge 회귀, 평균 오차(MAE) 약 **±{comp_mae:,.1f}**
- 적합 직무: 스킬 조합으로 직무를 분류하는 로지스틱 회귀
- 키워드: Kiwi 형태소 분석기로 명사·영문만 추출

⚠️ 가상 데이터로 만든 데모라 숫자 자체보다 **분석 흐름과 기능**을 봐 주세요.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("💰 시장 예상 연봉", f"{pred_sal:,.0f}만원",
          f"구간 {pred_sal - salary_mae:,.0f} ~ {pred_sal + salary_mae:,.0f}만원", delta_color="off",
          help="대표 직무·산업·규모와 보유 스킬 기준. 구간은 모델의 평균 오차(MAE) 범위입니다.")
c2.metric("🔥 예상 경쟁률", f"{pred_comp:.1f} : 1", f"난이도: {comp_grade}", delta_color="off",
          help=f"하위 기준 {comp_low:.0f} 이하면 '여유', 상위 기준 {comp_high:.0f} 이상이면 '치열'로 표시합니다.")
c3.metric("🧭 내 스킬 1순위 적합 직무", f"{top5_jobs.index[0]}", f"적합 확률 {top5_jobs.iloc[0]}%",
          delta_color="off")
c4.metric("📋 지원 가능 공고 수", f"{len(elig):,}건", f"전체 {len(df_master):,}건 중", delta_color="off",
          help="학력·경력 조건만으로 거른 공고 수입니다.")

st.divider()

if len(elig) == 0:
    st.warning("현재 학력·경력 조건으로 지원 가능한 공고가 없습니다. 왼쪽 사이드바 조건을 조정해 보세요.")
    st.stop()

elig['스킬매칭률(%)'] = elig['skill_list'].apply(lambda req: match_rate(req, my_skills))
elig['부족스킬'] = elig['skill_list'].apply(
    lambda req: ', '.join(sorted(set(req) - my_skills)) if (set(req) - my_skills) else '100% 충족'
)
elig['조건부합점수'] = (
    elig['job'].isin(pref_jobs).astype(int) * 50 +
    elig['industry'].isin(pref_inds).astype(int) * 30 +
    elig['company_size'].isin(pref_sizes).astype(int) * 20
)
sal_min, sal_max = elig['salary_filled'].min(), elig['salary_filled'].max()
elig['연봉점수'] = (elig['salary_filled'] - sal_min) / (sal_max - sal_min + 1e-9) * 100
elig['복지점수'] = (elig['welfare_filled'] / 5.0) * 100

w_sum = w_skill + w_pref + w_welfare + w_salary
if w_sum == 0:
    w_skill = w_pref = w_welfare = w_salary = 25
    w_sum = 100

elig['종합적합도'] = (
    elig['스킬매칭률(%)'] * (w_skill / w_sum) +
    elig['조건부합점수'] * (w_pref / w_sum) +
    elig['복지점수'] * (w_welfare / w_sum) +
    elig['연봉점수'] * (w_salary / w_sum)
).round(1)

target_pool = elig[elig['job'].isin(pref_jobs)] if pref_jobs else elig
pool_label = "희망 직무" if pref_jobs else "지원 가능 전체"
if len(target_pool) == 0:
    target_pool = elig
    pool_label = "지원 가능 전체"

tab1, tab2, tab3 = st.tabs([
    "📊 역량 갭(Gap) & 스킬 시뮬레이션",
    "🏆 내 가중치 맞춤 추천 공고",
    "📝 자소서·포폴 공략 키워드 (Kiwi)"
])

# ------------------------------------------
# TAB 1. 역량 갭 & 스킬 시뮬레이션
# ------------------------------------------
with tab1:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🧭 보유 스킬 기준 적합 직무 TOP 5")
        st.caption("지금 가진 스킬 조합이 어떤 직무 공고의 스킬 구성과 가장 닮았는지 보여 줍니다.")
        df_top5 = top5_jobs.reset_index()
        df_top5.columns = ['직무', '적합 확률(%)']
        df_top5['희망 여부'] = np.where(df_top5['직무'].isin(pref_jobs), '희망 직무', '기타')
        fig = px.bar(df_top5.iloc[::-1], x='적합 확률(%)', y='직무', orientation='h', text='적합 확률(%)',
                     color='희망 여부', color_discrete_map={'희망 직무': C_HAVE, '기타': C_BASE})
        fig.update_traces(texttemplate='%{text}%', textposition='outside', cliponaxis=False)
        fig.update_layout(height=360, margin=dict(l=0, r=30, t=10, b=0), yaxis_title=None,
                          legend=dict(orientation='h', y=-0.2, title=None))
        st.plotly_chart(fig, width='stretch')

    with col_right:
        st.subheader(f"📌 {pool_label} 공고 요구 스킬 TOP 15")
        st.caption(f"{pool_label} 공고 {len(target_pool):,}건 중 해당 스킬을 요구하는 공고 비율")
        sk = target_pool['skill_list'].explode().dropna().value_counts().head(15).reset_index()
        sk.columns = ['스킬', '공고 수']
        sk['요구 비율(%)'] = (sk['공고 수'] / len(target_pool) * 100).round(1)
        sk['상태'] = np.where(sk['스킬'].isin(my_skills), '보유', '미보유')
        fig = px.bar(sk.iloc[::-1], x='요구 비율(%)', y='스킬', orientation='h', color='상태',
                     text='요구 비율(%)', color_discrete_map={'보유': C_HAVE, '미보유': C_MISS})
        fig.update_traces(texttemplate='%{text}%', textposition='outside', cliponaxis=False)
        fig.update_layout(height=420, margin=dict(l=0, r=30, t=10, b=0), yaxis_title=None,
                          legend=dict(orientation='h', y=-0.15, title=None))
        st.plotly_chart(fig, width='stretch')

    st.divider()
    st.subheader("🧪 스킬 시뮬레이션: 이 스킬을 배우면 무엇이 달라질까?")
    missing_top = [s for s in sk['스킬'] if s not in my_skills]
    add_skills = st.multiselect(
        "새로 배울 스킬을 골라 보세요 (희망 직무 공고에서 많이 요구하는 미보유 스킬 순)",
        options=missing_top + [s for s in all_skills if s not in my_skills and s not in missing_top],
        default=missing_top[:1]
    )
    if add_skills:
        sim_skills = my_skills | set(add_skills)
        before_rate = target_pool['skill_list'].apply(lambda r: match_rate(r, my_skills))
        after_rate = target_pool['skill_list'].apply(lambda r: match_rate(r, sim_skills))
        before_ok = int((before_rate >= 50).sum())
        after_ok = int((after_rate >= 50).sum())
        sim_sal = predict_salary(sim_skills, **ctx)

        s1, s2, s3 = st.columns(3)
        s1.metric("평균 스킬 매칭률", f"{after_rate.mean():.1f}%", f"{after_rate.mean() - before_rate.mean():+.1f}%p")
        s2.metric("매칭률 50% 이상 공고", f"{after_ok:,}건", f"{after_ok - before_ok:+,}건")
        s3.metric("예상 연봉", f"{sim_sal:,.0f}만원", f"{sim_sal - pred_sal:+,.0f}만원",
                  help="연봉 모델이 학습한 스킬별 영향 기준입니다. 가상 데이터라 스킬을 더해도 소폭 내려갈 수 있어요.")

        # 학습 우선순위 표: 스킬 하나씩 추가했을 때 50% 이상 공고가 몇 건 늘어나는지
        gains = []
        for s in missing_top[:10]:
            r = target_pool['skill_list'].apply(lambda req: match_rate(req, my_skills | {s}))
            gains.append({'스킬': s, '매칭 50%↑ 공고 증가': int((r >= 50).sum()) - before_ok,
                          '평균 매칭률 상승(%p)': round(r.mean() - before_rate.mean(), 1)})
        if gains:
            st.markdown("**📚 하나만 배운다면? 스킬별 효과 순위**")
            st.dataframe(pd.DataFrame(gains).sort_values('매칭 50%↑ 공고 증가', ascending=False),
                         hide_index=True, width='stretch')
    else:
        st.info("배울 스킬을 하나 이상 고르면 변화량을 계산해 드려요.")

# ------------------------------------------
# TAB 2. 가중치 맞춤 추천 공고
# ------------------------------------------
with tab2:
    st.subheader("🏆 내 가중치 맞춤 추천 공고")
    st.caption(f"현재 가중치: 스킬 {w_skill/w_sum:.0%} · 희망조건 {w_pref/w_sum:.0%} · "
               f"복지 {w_welfare/w_sum:.0%} · 연봉 {w_salary/w_sum:.0%} (사이드바 3번에서 조정)")

    o1, o2, o3 = st.columns([2, 1, 1])
    sort_mode = o1.radio(
        "정렬 방식",
        ["종합적합도 순 (가중치 합산)", "희망 직무 순서 우선 → 종합적합도"],
        horizontal=True,
        help="가중치 합산은 다른 조건이 좋으면 덜 원하는 직무가 위로 올라올 수 있어요. "
             "직무 우선은 사이드바에 고른 희망 직무 순서를 절대 기준으로 먼저 정렬합니다."
    )
    only_pref = o2.checkbox("희망 직무만 보기", value=True)
    top_n = o3.selectbox("표시 개수", [10, 20, 50], index=1)

    rec = target_pool if only_pref else elig
    if sort_mode.startswith("희망 직무"):
        job_rank = {j: i for i, j in enumerate(pref_jobs)}
        rec = rec.assign(_rank=rec['job'].map(job_rank).fillna(len(pref_jobs)))
        rec = rec.sort_values(['_rank', '종합적합도'], ascending=[True, False])
    else:
        rec = rec.sort_values('종합적합도', ascending=False)

    show = rec.head(top_n)[['종합적합도', 'company', 'job', 'industry', 'company_size', 'region',
                            'employment_type', 'salary_filled', 'welfare_filled', '스킬매칭률(%)', '부족스킬']]
    show = show.rename(columns={'company': '회사', 'job': '직무', 'industry': '산업', 'company_size': '규모',
                                'region': '지역', 'employment_type': '고용형태', 'salary_filled': '연봉(만원)',
                                'welfare_filled': '복지평점'})
    st.dataframe(
        show, hide_index=True, width='stretch',
        column_config={
            '종합적합도': st.column_config.ProgressColumn('종합적합도', min_value=0, max_value=100, format="%.1f"),
            '스킬매칭률(%)': st.column_config.ProgressColumn('스킬매칭률', min_value=0, max_value=100, format="%.0f%%"),
            '연봉(만원)': st.column_config.NumberColumn(format="%d"),
        }
    )
    st.download_button("⬇️ 추천 공고 CSV 다운로드", show.to_csv(index=False).encode('utf-8-sig'),
                       file_name="추천공고.csv", mime="text/csv")

    st.markdown("**🔎 상위 공고 상세 보기**")
    for _, r in rec.head(5).iterrows():
        with st.expander(f"{r['company']} · {r['job']} · 적합도 {r['종합적합도']}"):
            d1, d2, d3 = st.columns(3)
            d1.markdown(f"**산업** {r['industry']}  \n**규모** {r['company_size']}  \n**지역** {r['region']}")
            d2.markdown(f"**고용형태** {r['employment_type']}  \n**근무형태** {r['remote_type']}  \n"
                        f"**경력** {r['experience']}")
            d3.markdown(f"**연봉** {r['salary_filled']:,.0f}만원  \n**복지평점** {r['welfare_filled']}  \n"
                        f"**부족 스킬** {r['부족스킬']}")
            st.caption(r['description'])

# ------------------------------------------
# TAB 3. 자소서·포폴 공략 키워드
# ------------------------------------------
with tab3:
    st.subheader(f"📝 {pool_label} 공고가 쓰는 언어")
    st.caption("공고 본문을 Kiwi로 형태소 분석해 명사·영문만 뽑았습니다. '데이터', '분석'처럼 어디에나 나오는 단어는 뺐어요.")

    extra_stop = st.text_input("추가로 뺄 단어 (쉼표로 구분)", value="",
                               placeholder="예: 담당, 업무")
    stopwords = tuple(sorted(DEFAULT_STOPWORDS | {w.strip() for w in extra_stop.split(',') if w.strip()}))

    pool_freq, pool_df, n_pool = keyword_counts(tuple(target_pool['posting_id']), stopwords)
    all_freq, all_df, n_all = keyword_counts(tuple(df_master['posting_id']), stopwords)

    k1, k2 = st.columns(2)
    with k1:
        st.markdown("**🔤 가장 많이 나오는 키워드 TOP 20**")
        kw = pd.DataFrame(pool_freq.most_common(20), columns=['키워드', '빈도'])
        fig = px.bar(kw.iloc[::-1], x='빈도', y='키워드', orientation='h', text='빈도',
                     color_discrete_sequence=[C_HAVE])
        fig.update_traces(textposition='outside', cliponaxis=False)
        fig.update_layout(height=520, margin=dict(l=0, r=30, t=10, b=0), yaxis_title=None)
        st.plotly_chart(fig, width='stretch')

    with k2:
        st.markdown("**🎯 이 직무에서 '특히' 많이 나오는 키워드**")
        st.caption("전체 공고 대비 희망 직무 공고에 등장하는 비율이 몇 배인지 (5개 공고 이상 등장한 단어만)")
        lift = []
        for w, dfc in pool_df.items():
            if dfc >= 5 and all_df[w] > 0:
                lift.append({'키워드': w, '등장 공고 비율(%)': round(dfc / n_pool * 100, 1),
                             '전체 대비(배)': round((dfc / n_pool) / (all_df[w] / n_all), 2)})
        if lift:
            lift_df = pd.DataFrame(lift).sort_values('전체 대비(배)', ascending=False).head(20)
            fig = px.bar(lift_df.iloc[::-1], x='전체 대비(배)', y='키워드', orientation='h',
                         text='전체 대비(배)', color_discrete_sequence=[C_MISS])
            fig.add_vline(x=1, line_dash='dash', line_color=C_BASE)
            fig.update_traces(texttemplate='%{text}배', textposition='outside', cliponaxis=False)
            fig.update_layout(height=520, margin=dict(l=0, r=30, t=10, b=0), yaxis_title=None)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("비교할 만큼 공고 수가 충분하지 않아요. 희망 직무를 더 넓혀 보세요.")

    st.divider()
    st.subheader("✍️ 내 자소서·포폴 문장 키워드 점검")
    my_text = st.text_area(
        "자소서나 포폴 문단을 붙여 넣으면, 위 TOP 20 키워드 중 몇 개를 담고 있는지 확인해 드려요.",
        height=150,
        placeholder="예: OTT 구독 고객 1,000명의 이탈 데이터를 분석해 결제수단 미등록 고객의 이탈률이 4배 높다는 것을 발견하고..."
    )
    if my_text.strip():
        my_nouns = set(extract_nouns(my_text, set(stopwords)))
        top_kw = [w for w, _ in pool_freq.most_common(20)]
        hit = [w for w in top_kw if w in my_nouns]
        miss = [w for w in top_kw if w not in my_nouns]
        st.metric("핵심 키워드 커버리지", f"{len(hit)} / {len(top_kw)}개", f"{len(hit) / len(top_kw):.0%}",
                  delta_color="off")
        m1, m2 = st.columns(2)
        m1.success("✅ 담고 있는 키워드: " + (', '.join(hit) if hit else '없음'))
        m2.warning("➕ 넣어 볼 만한 키워드: " + (', '.join(miss[:10]) if miss else '모두 포함!'))
