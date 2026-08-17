-- ============================================================================
-- 信贷客户逾期风险预测 · UDP 平台纯 SQL 特征工程脚本
-- ============================================================================
-- 目标环境：支持 MySQL 8.0 语法（含窗口函数）的数据库，模拟 UDP 数据平台。
-- 观察点  ：'2024-12-31'。所有特征只允许使用观察点之前的数据；
--            表现期（2025-01-01 ~ 2025-06-30）的逾期记录只用于构造目标变量。
-- 输出    ：modeling_wide_table —— 每客户一行，包含全部候选特征与目标变量。
--
-- 使用说明：
--   1) UDP 平台上 6 张原始表已存在，直接执行本脚本即可；
--   2) 本地 MySQL 练习时，先执行第 0 节建表 + LOAD DATA 装载 CSV；
--   3) 脚本按业务域分块：预处理 -> 基础类 -> 征信类 -> 交易类 -> 资产类
--      -> 工商类 -> 历史逾期类 -> 目标变量 -> 宽表，每块注释说明计算逻辑。
-- ============================================================================


-- ============================================================================
-- 0. 建库建表与数据装载（UDP 平台上可整段跳过，表已由平台提供）
-- ============================================================================
CREATE DATABASE IF NOT EXISTS udp_practice DEFAULT CHARACTER SET utf8mb4;
USE udp_practice;

DROP TABLE IF EXISTS customer_info;
CREATE TABLE customer_info (
  cust_id     VARCHAR(20) PRIMARY KEY,
  age         FLOAT,
  gender      VARCHAR(8),
  education   VARCHAR(16),
  marriage    VARCHAR(8),
  hukou_type  VARCHAR(16),
  open_date   DATE,
  cust_source VARCHAR(16)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

DROP TABLE IF EXISTS credit_query;
CREATE TABLE credit_query (
  cust_id        VARCHAR(20),
  query_date     DATE,
  query_org_type VARCHAR(8),
  query_reason   VARCHAR(16),
  query_cnt      INT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

DROP TABLE IF EXISTS transaction_log;
CREATE TABLE transaction_log (
  cust_id              VARCHAR(20),
  trans_date           DATE,
  trans_time           TIME,
  trans_amt            DOUBLE,
  trans_type           VARCHAR(8),
  trans_channel        VARCHAR(8),
  balance_after_trans  DOUBLE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

DROP TABLE IF EXISTS balance_sheet;
CREATE TABLE balance_sheet (
  cust_id              VARCHAR(20),
  report_date          DATE,
  total_asset          DOUBLE,
  total_liability      DOUBLE,
  current_asset        DOUBLE,
  current_liability    DOUBLE,
  inventory            DOUBLE,
  revenue              DOUBLE,
  net_profit           DOUBLE,
  cash_flow_operating  DOUBLE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

DROP TABLE IF EXISTS company_info;
CREATE TABLE company_info (
  cust_id             VARCHAR(20),
  company_type        VARCHAR(16),
  registered_capital  DOUBLE,
  establish_date      DATE,
  industry_code       VARCHAR(16),
  annual_check_status VARCHAR(8)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

DROP TABLE IF EXISTS overdue_history;
CREATE TABLE overdue_history (
  cust_id      VARCHAR(20),
  overdue_date DATE,
  overdue_days INT,
  overdue_amt  DOUBLE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 本地练习时用 LOAD DATA 装载 CSV（路径按实际情况修改；UDP 平台无需此步）
-- LOAD DATA LOCAL INFILE 'D:/1javaproject/datalake/udp_scorecard/data/customer_info.csv'
--   INTO TABLE customer_info CHARACTER SET utf8mb4
--   FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' IGNORE 1 LINES;
-- ...（其余 5 张表同理）


-- ============================================================================
-- 1. 数据质量预处理（先做，保证后续聚合口径一致）
-- ============================================================================

-- 1.1 交易流水：剔除完全重复的记录（数据质量问题：重复记录）
DROP TEMPORARY TABLE IF EXISTS txn_dedup;
CREATE TEMPORARY TABLE txn_dedup AS
SELECT DISTINCT cust_id, trans_date, trans_time, trans_amt,
                trans_type, trans_channel, balance_after_trans
FROM transaction_log;

-- 1.2 征信查询：剔除重复记录，并剔除未来日期（> 观察点的日期属于数据错误，
--     特征只能用观察点之前的数据，2025 年的查询记录一律丢弃）
DROP TEMPORARY TABLE IF EXISTS query_dedup;
CREATE TEMPORARY TABLE query_dedup AS
SELECT DISTINCT cust_id, query_date, query_org_type, query_reason, query_cnt
FROM credit_query
WHERE query_date <= '2024-12-31';

-- 1.3 资产负债表：去重并按 report_date 倒序编号（rn=1 最新，rn=2 次新），
--     供"最新比率"与"近两期变化"两类特征使用
DROP TEMPORARY TABLE IF EXISTS bs_ranked;
CREATE TEMPORARY TABLE bs_ranked AS
SELECT *,
       ROW_NUMBER() OVER (PARTITION BY cust_id ORDER BY report_date DESC) AS rn
FROM balance_sheet
WHERE report_date <= '2024-12-31';

-- 1.4 年龄统计量：异常值用"众数"填充、缺失值用"中位数"填充
--     业务原因：年龄异常（<18 或 >80）多为录入错误，用出现次数最多的年龄
--     （众数）填充最贴近真实分布；缺失比例低，用稳健的中位数填充。
DROP TEMPORARY TABLE IF EXISTS age_stats;
CREATE TEMPORARY TABLE age_stats AS
SELECT
  (SELECT age FROM customer_info
   WHERE age BETWEEN 18 AND 80
   GROUP BY age ORDER BY COUNT(*) DESC, age LIMIT 1) AS age_mode,
  (SELECT AVG(age) FROM (
     SELECT age,
            ROW_NUMBER() OVER (ORDER BY age) AS rn,
            COUNT(*) OVER () AS n
     FROM customer_info WHERE age BETWEEN 18 AND 80
   ) t WHERE rn IN (FLOOR((n + 1) / 2), CEIL((n + 1) / 2))) AS age_median;

-- 1.5 客户基础表：清洗年龄 + 分类变量编码（性别/学历/婚姻/户籍/获客渠道）
DROP TEMPORARY TABLE IF EXISTS base;
CREATE TEMPORARY TABLE base AS
SELECT
  c.cust_id,
  c.open_date,
  CASE WHEN c.age BETWEEN 18 AND 80 THEN c.age
       WHEN c.age IS NULL THEN (SELECT age_median FROM age_stats)
       ELSE (SELECT age_mode FROM age_stats) END AS age,
  CASE WHEN c.gender = '男' THEN 1 ELSE 0 END AS gender,
  CASE c.education WHEN '小学' THEN 1 WHEN '初中' THEN 2 WHEN '高中' THEN 3
                   WHEN '大专' THEN 4 WHEN '本科' THEN 5 WHEN '硕士' THEN 6
                   WHEN '博士' THEN 7 ELSE 0 END AS education_code,  -- 0=未知/乱码
  CASE c.marriage WHEN '未婚' THEN 0 WHEN '已婚' THEN 1
                  WHEN '离异' THEN 2 WHEN '丧偶' THEN 3 ELSE 0 END AS marriage_code,
  CASE c.hukou_type WHEN '本地城镇' THEN 0 WHEN '本地农村' THEN 1
                    WHEN '外地城镇' THEN 2 WHEN '外地农村' THEN 3 ELSE 0 END AS hukou_code,
  CASE c.cust_source WHEN '网点自然增长' THEN 0 WHEN '线上APP' THEN 1
                     WHEN '客户转介' THEN 2 WHEN '广告投放' THEN 3
                     WHEN '合作渠道' THEN 4 ELSE 0 END AS cust_source_code
FROM customer_info c;


-- ============================================================================
-- 2. 【征信类特征】近 1/3/6/12 个月查询次数（含银行/非银拆分）、
--    距最近查询天数、近 6 个月机构类型数、白户标志
-- ============================================================================
-- 业务逻辑：征信查询（尤其是小贷/消金等非银查询）频繁，通常反映客户
-- 资金紧张、四处申贷，逾期风险更高；白户（无征信记录）单独标记，
-- 查询次数用 -1 填充以区别于"查询 0 次"。
DROP TEMPORARY TABLE IF EXISTS credit_feat;
CREATE TEMPORARY TABLE credit_feat AS
SELECT
  c.cust_id,
  CASE WHEN qd.cust_id IS NULL THEN 1 ELSE 0 END AS is_credit_white,           -- 白户标志
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-12-01' THEN qd.query_cnt END), 0) END AS query_cnt_1m,   -- 近1个月查询次数
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-10-01' THEN qd.query_cnt END), 0) END AS query_cnt_3m,   -- 近3个月查询次数
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-07-01' THEN qd.query_cnt END), 0) END AS query_cnt_6m,   -- 近6个月查询次数
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-01-01' THEN qd.query_cnt END), 0) END AS query_cnt_12m,  -- 近12个月查询次数
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-10-01' AND qd.query_org_type = '银行' THEN qd.query_cnt END), 0) END AS bank_query_3m,   -- 近3个月银行查询
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-07-01' AND qd.query_org_type = '银行' THEN qd.query_cnt END), 0) END AS bank_query_6m,   -- 近6个月银行查询
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-10-01' AND qd.query_org_type <> '银行' THEN qd.query_cnt END), 0) END AS nonbank_query_3m, -- 近3个月非银查询
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(SUM(CASE WHEN qd.query_date >= '2024-07-01' AND qd.query_org_type <> '银行' THEN qd.query_cnt END), 0) END AS nonbank_query_6m, -- 近6个月非银查询
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE DATEDIFF('2024-12-31', MAX(qd.query_date)) END AS days_since_last_query,  -- 距最近一次查询天数（越小越危险）
  CASE WHEN qd.cust_id IS NULL THEN -1
       ELSE COALESCE(COUNT(DISTINCT CASE WHEN qd.query_date >= '2024-07-01' THEN qd.query_org_type END), 0) END AS query_org_nunique_6m  -- 近6个月查询机构类型数
FROM base c
LEFT JOIN query_dedup qd ON c.cust_id = qd.cust_id
GROUP BY c.cust_id, qd.cust_id;


-- ============================================================================
-- 3. 【交易类特征】近 1/3/6 个月笔数/总额/均值/标准差、金额环比、
--    入出金比、夜间交易占比、渠道多样性、负余额次数
-- ============================================================================
-- 业务逻辑：交易金额波动大、夜间交易占比高、频繁透支通常反映现金流不稳定；
-- 入金占比高说明有稳定收入来源，风险相对较低。
DROP TEMPORARY TABLE IF EXISTS txn_feat;
CREATE TEMPORARY TABLE txn_feat AS
SELECT
  c.cust_id,
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-12-01' THEN 1 ELSE 0 END), 0) AS trans_count_1m,   -- 近1个月笔数
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-10-01' THEN 1 ELSE 0 END), 0) AS trans_count_3m,   -- 近3个月笔数
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-07-01' THEN 1 ELSE 0 END), 0) AS trans_count_6m,   -- 近6个月笔数
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-10-01' THEN t.trans_amt ELSE 0 END), 0) AS trans_sum_3m,   -- 近3个月金额合计
  COALESCE(AVG(CASE WHEN t.trans_date >= '2024-10-01' THEN t.trans_amt END), 0) AS trans_mean_3m,  -- 近3个月金额均值
  COALESCE(STDDEV(CASE WHEN t.trans_date >= '2024-10-01' THEN t.trans_amt END), 0) AS trans_std_3m,  -- 近3个月金额标准差（波动）
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-07-01' THEN t.trans_amt ELSE 0 END), 0) AS trans_sum_6m,   -- 近6个月金额合计
  COALESCE(AVG(CASE WHEN t.trans_date >= '2024-07-01' THEN t.trans_amt END), 0) AS trans_mean_6m,  -- 近6个月金额均值
  COALESCE(STDDEV(CASE WHEN t.trans_date >= '2024-07-01' THEN t.trans_amt END), 0) AS trans_std_6m,  -- 近6个月金额标准差
  -- 近3个月金额环比：(近3月 - 前3月) / |前3月|；前3月无交易时置 0
  COALESCE(
    (SUM(CASE WHEN t.trans_date >= '2024-10-01' THEN t.trans_amt ELSE 0 END)
     - SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_date < '2024-10-01' THEN t.trans_amt ELSE 0 END))
    / NULLIF(ABS(SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_date < '2024-10-01' THEN t.trans_amt ELSE 0 END)), 0),
    0) AS trans_sum_mom_3m,
  -- 近6个月入金/出金比：入金合计 / |出金合计|；无出金时置 99（只进不出）
  CASE WHEN COALESCE(SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_amt < 0 THEN t.trans_amt END), 0) = 0
       THEN CASE WHEN COALESCE(SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_amt > 0 THEN t.trans_amt END), 0) > 0
                 THEN 99 ELSE 0 END
       ELSE COALESCE(SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_amt > 0 THEN t.trans_amt END), 0)
            / ABS(SUM(CASE WHEN t.trans_date >= '2024-07-01' AND t.trans_amt < 0 THEN t.trans_amt END)) END AS in_out_ratio_6m,
  -- 近3个月夜间交易（22:00-06:00）占比
  COALESCE(
    SUM(CASE WHEN t.trans_date >= '2024-10-01'
             AND (HOUR(t.trans_time) >= 22 OR HOUR(t.trans_time) < 6) THEN 1 ELSE 0 END)
    / NULLIF(SUM(CASE WHEN t.trans_date >= '2024-10-01' THEN 1 ELSE 0 END), 0),
    0) AS night_ratio_3m,
  -- 近6个月交易渠道多样性（用了几种渠道）
  COUNT(DISTINCT CASE WHEN t.trans_date >= '2024-07-01' THEN t.trans_channel END) AS channel_nunique_6m,
  -- 近3个月负余额（透支）次数
  COALESCE(SUM(CASE WHEN t.trans_date >= '2024-10-01' AND t.balance_after_trans < 0 THEN 1 ELSE 0 END), 0) AS trans_neg_balance_count_3m
FROM base c
LEFT JOIN txn_dedup t ON c.cust_id = t.cust_id
GROUP BY c.cust_id;


-- ============================================================================
-- 4. 【资产类特征】最新资产负债率、流动比率、速动比率、净利润率、
--    近两期资产负债率变化、总资产
-- ============================================================================
-- 业务逻辑：负债率越高、流动性越差，还款缓冲越薄，违约概率越大；
-- 净利润率反映经营盈利能力。
DROP TEMPORARY TABLE IF EXISTS asset_feat;
CREATE TEMPORARY TABLE asset_feat AS
SELECT
  c.cust_id,
  b1.total_asset AS total_asset,                                    -- 最新总资产
  b1.total_liability / NULLIF(b1.total_asset, 0) AS debt_ratio,     -- 最新资产负债率
  b1.current_asset / NULLIF(b1.current_liability, 0) AS current_ratio,  -- 流动比率
  GREATEST(b1.current_asset - b1.inventory, 0) / NULLIF(b1.current_liability, 0) AS quick_ratio,  -- 速动比率
  b1.net_profit / NULLIF(b1.revenue, 0) AS net_margin,              -- 净利润率
  -- 近两期资产负债率变化（需要至少两期报表；只有一期则为 NULL）
  (b1.total_liability / NULLIF(b1.total_asset, 0)
   - b2.total_liability / NULLIF(b2.total_asset, 0)) AS debt_ratio_change
FROM base c
LEFT JOIN bs_ranked b1 ON c.cust_id = b1.cust_id AND b1.rn = 1
LEFT JOIN bs_ranked b2 ON c.cust_id = b2.cust_id AND b2.rn = 2;


-- ============================================================================
-- 5. 【工商类特征】公司经营年限、是否个体工商户、注册资本分档、
--    成立日期错误标志、是否有工商信息
-- ============================================================================
-- 业务逻辑：经营年限越长通常越稳健；个体工商户抗风险能力相对弱；
-- 注册资本缺失/为 0 单独分档，避免当作真实数值。
DROP TEMPORARY TABLE IF EXISTS company_feat;
CREATE TEMPORARY TABLE company_feat AS
SELECT
  c.cust_id,
  CASE WHEN co.cust_id IS NULL THEN 0 ELSE 1 END AS has_company,     -- 是否有工商信息
  CASE WHEN co.company_type = '个体工商户' THEN 1 ELSE 0 END AS is_sole_proprietor,  -- 是否个体工商户
  CASE WHEN co.establish_date IS NOT NULL AND co.establish_date < DATE_SUB(c.open_date, INTERVAL ROUND(c.age * 365) DAY)
       THEN 1 ELSE 0 END AS company_date_err,                        -- 成立日期早于出生日期（数据错误）
  DATEDIFF('2024-12-31', co.establish_date) / 365.25 AS company_age_years,  -- 公司经营年限
  -- 注册资本分档：0 或空 -> 0（缺失档）；<50万 -> 1；<500万 -> 2；<5000万 -> 3；>=5000万 -> 4
  CASE WHEN co.registered_capital IS NULL OR co.registered_capital <= 0 THEN 0
       WHEN co.registered_capital < 500000 THEN 1
       WHEN co.registered_capital < 5000000 THEN 2
       WHEN co.registered_capital < 50000000 THEN 3
       ELSE 4 END AS reg_capital_bucket
FROM base c
LEFT JOIN company_info co ON c.cust_id = co.cust_id;


-- ============================================================================
-- 6. 【历史逾期类特征】观察点前历史逾期最大天数/次数/标志
-- ============================================================================
-- ⚠️ 泄露风险提示：历史逾期与目标变量（未来逾期）高度同源，
-- 实战中通常不允许入模；此处仅作为候选特征生成，供对比论证使用。
DROP TEMPORARY TABLE IF EXISTS hist_overdue_feat;
CREATE TEMPORARY TABLE hist_overdue_feat AS
SELECT
  c.cust_id,
  COALESCE(h.hist_overdue_max_days, 0) AS hist_overdue_max_days,  -- 历史最大逾期天数
  COALESCE(h.hist_overdue_count, 0)   AS hist_overdue_count,      -- 历史逾期次数
  CASE WHEN h.hist_overdue_count IS NULL OR h.hist_overdue_count = 0
       THEN 0 ELSE 1 END AS hist_overdue_flag                     -- 是否有历史逾期
FROM base c
LEFT JOIN (
  SELECT cust_id,
         MAX(overdue_days) AS hist_overdue_max_days,
         COUNT(*)          AS hist_overdue_count
  FROM overdue_history
  WHERE overdue_date <= '2024-12-31'      -- 只用观察点前的历史逾期
  GROUP BY cust_id
) h ON c.cust_id = h.cust_id;


-- ============================================================================
-- 7. 目标变量：观察点之后 6 个月（2025-01-01 ~ 2025-06-30）是否发生
--    逾期 >= 30 天的事件（表现期数据只允许用于构造目标，绝不能作为特征）
-- ============================================================================
DROP TEMPORARY TABLE IF EXISTS target_tbl;
CREATE TEMPORARY TABLE target_tbl AS
SELECT
  c.cust_id,
  CASE WHEN p.cust_id IS NOT NULL THEN 1 ELSE 0 END AS is_overdue
FROM base c
LEFT JOIN (
  SELECT DISTINCT cust_id
  FROM overdue_history
  WHERE overdue_date BETWEEN '2025-01-01' AND '2025-06-30'
    AND overdue_days >= 30
) p ON c.cust_id = p.cust_id;


-- ============================================================================
-- 8. 输出宽表：每客户一行，全部候选特征 + 目标变量
-- ============================================================================
DROP TABLE IF EXISTS modeling_wide_table;
CREATE TABLE modeling_wide_table AS
SELECT
  c.cust_id,
  c.open_date,                 -- 仅用于时间切分，不进模型
  c.age,
  c.gender,
  c.education_code,
  c.marriage_code,
  c.hukou_code,
  c.cust_source_code,
  cf.is_credit_white,
  cf.query_cnt_1m,
  cf.query_cnt_3m,
  cf.query_cnt_6m,
  cf.query_cnt_12m,
  cf.bank_query_3m,
  cf.bank_query_6m,
  cf.nonbank_query_3m,
  cf.nonbank_query_6m,
  cf.days_since_last_query,
  cf.query_org_nunique_6m,
  tf.trans_count_1m,
  tf.trans_count_3m,
  tf.trans_count_6m,
  tf.trans_sum_3m,
  tf.trans_mean_3m,
  tf.trans_std_3m,
  tf.trans_sum_6m,
  tf.trans_mean_6m,
  tf.trans_std_6m,
  tf.trans_sum_mom_3m,
  tf.in_out_ratio_6m,
  tf.night_ratio_3m,
  tf.channel_nunique_6m,
  tf.trans_neg_balance_count_3m,
  af.total_asset,
  af.debt_ratio,
  af.current_ratio,
  af.quick_ratio,
  af.net_margin,
  af.debt_ratio_change,
  cof.has_company,
  cof.is_sole_proprietor,
  cof.company_date_err,
  cof.company_age_years,
  cof.reg_capital_bucket,
  hf.hist_overdue_max_days,    -- ⚠️ 泄露风险特征，默认不入模
  hf.hist_overdue_count,       -- ⚠️ 泄露风险特征，默认不入模
  hf.hist_overdue_flag,        -- ⚠️ 泄露风险特征，默认不入模
  t.is_overdue
FROM base c
LEFT JOIN credit_feat cf       ON c.cust_id = cf.cust_id
LEFT JOIN txn_feat tf          ON c.cust_id = tf.cust_id
LEFT JOIN asset_feat af        ON c.cust_id = af.cust_id
LEFT JOIN company_feat cof     ON c.cust_id = cof.cust_id
LEFT JOIN hist_overdue_feat hf ON c.cust_id = hf.cust_id
LEFT JOIN target_tbl t         ON c.cust_id = t.cust_id;

-- 说明：UDP 平台上可将其替换为视图/临时表（CREATE VIEW modeling_wide_view AS ...）
-- 本脚本共衍生 45 个候选特征（含 6 个基础类），供后续 IV/相关性筛选。
