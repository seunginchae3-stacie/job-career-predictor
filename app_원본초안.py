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

@st.cache_resource
def load_bundle():
    return joblib.load("career_bundle.pkl")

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
all_skills = bundle['all_skills']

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

# ==========================================
# 1. 왼쪽 사이드바: 취준생 개인 프로필 & 중요도 입력
# ==========================================
st.sidebar.title("👤 내 스펙 & 희망 조건")

st.sidebar.subheader("1) 기본 스펙")
education = st.sidebar.selectbox("최종 학력", ['고졸', '전문학사', '학사', '석사', '박사'], index=2)
required_years = st.sidebar.slider("보유 경력 (신입 = 0년)", min_value=0, max_value=10, value=0)
default_skills = [s for s in ['Python', 'SQL', 'Excel'] if s in all_skills]
my_skills_list = st.sidebar.multiselect("현재 보유 스킬", options=sorted(all_skills), default=default_skills)
my_skills = set(my_skills_list)

st.sidebar.subheader("2) 희망 채용 조건")
all_jobs = sorted(df_master['job'].unique())
all_inds = sorted(df_master['industry'].unique())
all_sizes = ['대기업', '중견기업', '스타트업', '중소기업']
all_regions = sorted(df_master['region'].unique())

pref_jobs = st.sidebar.multiselect(
    "희망 직무 (첫 번째가 대표 예측 기준)",
    options=all_jobs,
    default=[j for j in ['마케팅 데이터 분석가', 'CRM 데이터 분석가', '데이터 분석가'] if j in all_jobs]
)
pref_inds = st.sidebar.multiselect(
    "희망 산업",
    options=all_inds,
    default=[i for i in ['IT서비스', '이커머스', '콘텐츠'] if i in all_inds]
)
pref_sizes = st.sidebar.multiselect("희망 기업 규모", options=all_sizes, default=['대기업', '중견기업', '스타트업'])
region = st.sidebar.selectbox("희망 근무 지역", options=all_regions, index=all_regions.index('서울') if '서울' in all_regions else 0)
employment_type = st.sidebar.selectbox("희망 고용 형태", options=sorted(df_master['employment_type'].unique()))
remote_type = st.sidebar.selectbox("희망 근무 형태", options=sorted(df_master['remote_type'].unique()))
target_welfare = st.sidebar.slider("희망 복지 평점 (경쟁률 예측용)", 2.5, 5.0, 4.0, 0.1)

st.sidebar.subheader("3) 나만의 공고 추천 가중치")
st.sidebar.caption("중요하지 않은 항목은 0으로 내려도 됩니다.")
w_skill = st.sidebar.slider("보유 스킬 매칭률", 0, 100, 40, 5)
w_pref = st.sidebar.slider("희망 직무·산업·규모 부합도", 0, 100, 35, 5)
w_welfare = st.sidebar.slider("복지 점수", 0, 100, 15, 5)
w_salary = st.sidebar.slider("연봉 수준", 0, 100, 10, 5)

# ==========================================
# 2. 실시간 ML 예측 계산
# ==========================================
user_sk_vec = pd.DataFrame(0, index=[0], columns=job_skill_cols)
for sk in my_skills:
    if sk in user_sk_vec.columns:
        user_sk_vec[sk] = 1
job_probs = pd.Series(job_model.predict_proba(user_sk_vec)[0], index=job_model.classes_).sort_values(ascending=False)
top5_jobs = (job_probs.head(5) * 100).round(1)

main_job = pref_jobs[0] if pref_jobs else job_probs.index[0]
main_ind = pref_inds[0] if pref_inds else all_inds[0]
main_size = pref_sizes[0] if pref_sizes else all_sizes[0]

row_sal = pd.DataFrame(0.0, index=[0], columns=salary_cols)
row_sal['required_years'] = required_years
for col, val in [
    ('job', main_job), ('industry', main_ind), ('region', region),
    ('education', education), ('employment_type', employment_type),
    ('remote_type', remote_type), ('company_size', main_size)
]:
    c_name = f"{col}_{val}"
    if c_name in salary_cols:
        row_sal[c_name] = 1.0
for sk in my_skills:
    sk_col = f"skill_{sk}"
    if sk_col in salary_cols:
        row_sal[sk_col] = 1.0

pred_sal = float(salary_model.predict(row_sal)[0])

row_comp = pd.DataFrame(0.0, index=[0], columns=comp_cols)
row_comp['required_years'] = required_years
row_comp['salary'] = pred_sal
row_comp['welfare_score'] = target_welfare
for col, val in [
    ('job', main_job), ('industry', main_ind), ('region', region),
    ('education', education), ('employment_type', employment_type),
    ('remote_type', remote_type), ('company_size', main_size)
]:
    c_name = f"{col}_{val}"
    if c_name in comp_cols:
        row_comp[c_name] = 1.0

pred_comp = max(1.0, float(comp_model.predict(row_comp)[0]))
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
st.caption(f"예측 기준 조건: **{main_job}** · **{main_ind}** · **{main_size}** · **{region}** · **{education} / 경력 {required_years}년**")

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "💰 시장 예상 연봉",
    f"{pred_sal:,.0f}만원",
    f"구간 {pred_sal - salary_mae:,.0f} ~ {pred_sal + salary_mae:,.0f}만원",
    delta_color="off"
)
c2.metric(
    "🔥 예상 경쟁률",
    f"{pred_comp:.1f} : 1",
    f"난이도: {comp_grade}",
    delta_color="off"
)
c3.metric(
    "🧭 내 스킬 1순위 적합 직무",
    f"{top5_jobs.index[0]}",
    f"적합 확률 {top5_jobs.iloc[0]}%",
    delta_color="off"
)
c4.metric(
    "📋 지원 가능 공고 수",
    f"{len(elig):,}건",
    f"전체 {len(df_master):,}건 중",
    delta_color="off"
)

st.divider()

if len(elig) == 0:
    st.warning("현재 학력·경력 조건으로 지원 가능한 공고가 없습니다. 왼쪽 사이드바 조건을 조정해 보세요.")
    st.stop()

elig['스킬매칭률(%)'] = elig['skill_list'].apply(
    lambda req: round(len(my_skills & set(req)) / len(req) * 100, 1) if len(req) > 0 else 0.0
)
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
if len(target_pool) == 0:
    target_pool = elig

tab1, tab2, tab3 = st.tabs([
    "📊 역량 갭(Gap) & 스킬 시뮬레이션",
    "🏆 내 가중치 맞춤 추천 공고",
    "📝 자소서·포폴 공략 키워드 (Kiwi)"
])

with tab1:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🧭 보유 스킬 기준 적합 직무 TOP 5")
