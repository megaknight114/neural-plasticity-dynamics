# 深线性网络超临界训练的显式联合增长条件

## 两层 b=o(log m)，三层 b=o(sqrt(log m))；原 Gaussian、原任务表重访、增长 probe 与可核验的误差依赖

本报告承接 `deep_linear_phase_diagram_v2_package.zip`，不重建旧证书、不修改旧文件。所有新论证均为解析证明或有限精确代数。没有训练实验、Monte Carlo、随机样本或浮点轨迹。

**本轮的主要新结论。** 对固定输入维数、重复次数、标准化步长及严格超临界访问常数，两层的一个充分条件是 `b_m=o(log m)`，三层的一个充分条件是 `b_m=o(sqrt(log m))`。例如两层可直接取 `floor(sqrt(log m))`，三层可取 `floor((log m)^(1/3))`，两者均可取 `floor(log log m)`。结论控制完整 Gaussian 概率、相对慢矩阵和能量、真实末预测，并控制覆盖实际首次命中的增长 probe 时间。它不是先固定 b 后使用未指定的 M_j 的对角存在性陈述。

这些是充分条件，不是最优临界指数。没有证明 `b_m=m` 下普适塌缩。报告另外给出该路径可能进入的一个真正闭合的条件能量层；没有证明 Gaussian 历史一定进入该层。

---

# 1. 定义与结果总表

固定 n>=2、r>=2、0<delta<=1/2、0<beta<1、0<epsilon<1/2，置 a=sqrt(2epsilon)。深度 ell=2 或 3，隐藏宽度 m，所有层同步训练，无偏置，输入维数 n，损失为 ||p-y||²/2。第一层元素 IID N(0,1/n)，其余层元素 IID N(0,1/m)，各层独立。任务表和 q 独立 IID Unif(S^(n-1))，两条历史共用全部随机量。

置

\[
g_2=m^2,\quad g_3=m,\quad
\gamma=\frac{n\delta}{\ell-1},\quad
\chi=\frac{n\beta}{\ell-1},\quad
\eta=\gamma/m,\quad\alpha=\chi/m.
\]

这不等于固定物理参数步长。记真实 Jacobian Gram 为 K，并用

\[
\mathcal P=\frac{nK}{(\ell-1)m}
\]

表示初值趋于 I 的归一化速率。日程仍为

\[
S=(a_1^{b_m}\cdots a_N^{b_m})^r,
\qquad L=(a_1^{rb_m}\cdots a_N^{rb_m}).
\]

每个任务恰更新 rb_m 次，总更新数相同。tau 包含时刻零；D_B=min(tau_S,B)-min(tau_L,B)。

## 1.1 有限块参考曲线（定义于所有有限访问慢时间）

两层令 x_d=n h_d，

\[
x_d'=-2\gamma\frac{1-(1-\delta x_d)^d}{2-\delta x_d},
\quad x_d(0)=1,\quad \varphi_{2,d}=x_d.
\tag{1.1}
\]

三层令

\[
J(x)=\frac n\gamma x+\frac{x^n}\gamma-rac{x^2}{4}
-\frac{x^{n+1}}{n+1}-\frac{x^{2n}}{4n},
\]

\[
x_d'=-\frac{1-[1-\delta(x_d+x_d^n)/2]^d}{J'(x_d)},
\quad x_d(0)=1,\quad \varphi_{3,d}=(x_d+x_d^n)/2.
\tag{1.2}
\]

两式每个有限时间都严格为正。其长块边界及常数为

\[
\zeta_{*,2}=\frac1{n\delta}-\frac1{4n},\quad
C_2=\frac1{n\delta^2};
\qquad
\zeta_{*,3}=J(1),\quad C_3=\frac4{\delta^2}.
\tag{1.3}
\]

对历史 X，取

\[
(d_S,\zeta_S)=(b,rN/g_\ell),\qquad
(d_L,\zeta_L)=(rb,N/g_\ell),
\]

并定义确定性量

\[
\varphi_X=\varphi_{\ell,d_X}(\zeta_X),\quad
R_X=(1-\delta\varphi_X)^{d_X},\quad
v_X=\frac{1-R_X}{1+R_X}.
\tag{1.4}
\]

保留实际的 N/g，而非在指数公式中随意改为其极限。仅有 N/g->nu 不保证 b(N/g-nu)->0。

实际末端任务滤波量为

\[
Y_X^{(m)}=(1-R_X)\sum_{j=0}^{N-1}R_X^j a_{N-j}.
\tag{1.5}
\]

两侧使用同一张反向任务表，不能独立重抽。

## 1.2 主定理：显式增长类

**定理 A。** 固定 0<nu<infinity，N/g_ell->nu，b_m->infinity。下列充分条件下，第 2—6 节的定量包含、相对矩阵和增长 probe 结论成立：

\[
\boxed{\ell=2:\ b_m=o(\log m);\qquad
\ell=3:\ b_m=o(\sqrt{\log m}).}
\tag{1.6}
\]

特别可直接选择

\[
b_m=\max(1,\lfloor\sqrt{\log m}\rfloor)\quad(\ell=2),
\]

\[
b_m=\max(1,\lfloor(\log m)^{1/3}\rfloor)\quad(\ell=3).
\]

从某个 m 起定义即可；有限个小宽度的取值不影响定理。这些定义不含未指定的随 b 变化的门槛 M_j。

任意固定 nu（包括严格超临界）下，整个 Gaussian 实验满足：

\[
\frac{\|\mathcal P_X-\varphi_X I\|}{\varphi_X}\to0,
\qquad
\frac{\|p_X-Y_X^{(m)}\|}{\sqrt{v_X}}\to0
\tag{1.7}
\]

依概率。两层 H=W^TW/m，三层 H=W^TU^TUW/m，且 s=||v||²，则在完整历史上相对地

\[
H\sim (x_d/n)I,\qquad s\sim x_d^n.
\tag{1.8}
\]

三层还保持 C=W^TW/m->I/n。明确的概率和误差上界在第 2 节。

在真实 probe 中，直至覆盖理想命中的增长时域，也有相对于 sqrt(v_X) 的一致输出误差趋零，而不是仅固定 B 的陈述。

**定理 B：一个显式 N/g->infinity 的例子。** 两种深度都可直接取，m 足够大时，

\[
b_m=\lfloor\log\log m\rfloor,\qquad
N_m=\lfloor g_\ell(m)\log\log m\rfloor.
\tag{1.9}
\]

第 7 节的严格超临界结论仍成立。证明使用第 2 节对 Z 的显式依赖，不依赖重新选择 M_j。

---

# 2. 定量有限宽度引理与常数账本

本节是消除不透明对角门槛的核心。所有辅助量均为已给参数、m、D、Z 的确定函数；没有依赖样本选择分区或门槛。

取 0<nu_0<=N/g_ell<=Z/r，D>=rb>=2，R_0=D+10，并令

\[
\lambda=\frac{e^{-(n+1)^2(Z+1)(D+1)}}{64n}.
\tag{2.1}
\]

它小于整个参考区间上 h、s、参考 K/m 的一个固定分数。令

\[
P_0=2^{4n+60}\bigl(1+n+r+Z+\nu_0^{-1}+\gamma+\gamma^{-1}
+\chi+\chi^{-1}+(1-\beta)^{-1}+a^{-1}+(1-a)^{-1}\bigr)^8,
\]

\[
M_U^2=P_0(D+1)(R_0+1)^2,
\]

\[
A=\bigl[P_0(D+1)(R_0+1)(1+\lambda^{-1})(1+M_U^2)\bigr]^{100(n+1)}.
\tag{2.2}
\]

M_U 只用于三层；在两层中保留它作为统一的多项式外包无害。令 p_2=1,p_3=2，并置

\[
L_D=P_0(D+1)^{p_\ell},\qquad
G=A^{20}\exp((Z+1)L_D),\qquad
K_m=\lceil m^{1/256}\rceil.
\tag{2.3}
\]

这些常数极其保守，不用于估计实际需要的宽度。它们的用途是严格显示层数、块长和宽度之间的误差依赖。

**定量引理。** 若 m 足够大且满足以下可直接检查的条件

\[
G\le m^{1/4096},\qquad
K_m<N/4,\qquad
\exp(-\gamma\lambda K_m/2)\le m^{-1/4},
\tag{2.4}
\]

以及固定参数的初始余量条件 m>=max(2n+2,2^1024)，则存在一个事件，其补概率不超过

\[
\boxed{\frac{c_n}{(D+10)^2}+c_{n,r}m^{-1/256},}
\tag{2.5}
\]

在该事件上，两条历史的下列误差同时不超过

\[
\boxed{E_m=Gm^{-1/8}.}
\tag{2.6}
\]

这里 c_n,c_{n,r} 可取 2^16(n+1)^4(r+1)^2；不依赖 D、Z、m。

1. 以当前访问次数/g 比较时，H 对 (x_d/n)I 的相对误差、s 对 x_d^n 的相对误差、mathcal P 对 varphi_d I 的相对误差。三层 C 的绝对误差也被此界控制。每块内部使用块起点参考值，连续参考值之差另计入 O(D/g)。
2. 历史终点 ||p_X-Y_X^(m)||/sqrt(v_X)。
3. 令 c_X=1-beta varphi_X、

\[
H_X=\left\lceil\frac{2\log(8/a)}{\beta\varphi_X}\right\rceil,
\tag{2.7}
\]

则

\[
\max_{0\le k\le H_X}
\frac{\|p_{X,k}-q-c_X^k(Y_X^{(m)}-q)\|}{\sqrt{v_X}}
\le E_m.
\tag{2.8}
\]

相同事件还控制 probe 全程的相对速率：max_(k<=H_X)||mathcal P_(X,k)-varphi_X I||/varphi_X<=E_m。常数冗余允许统一的整数取整；当 E_m 小于固定余量时，实际 probe 在 H_X 之前必命中。

若只需要固定 B，(2.8) 可在 min(B,H_X) 上使用，或增加固定 B 到时域；没有必须假设未截断期望可积。

## 2.1 为什么 (2.4) 给出显式增长率

由 R_0+1<=11(D+1) 及定义，

\[
\log A\le C_A(D+1),
\]

其中可以取

\[
C_A=100(n+1)\{\log(340736n)+2\log P_0+5+(n+1)^2(Z+1)\}.
\tag{2.9}
\]

所以

\[
\boxed{\log G\le C_* (D+1)^{p_\ell},\qquad
C_*=20C_A+(Z+1)P_0.}
\tag{2.10}
\]

固定 Z 时，C_* 不依赖 D,m。这证明 (1.6) 最终满足 (2.4)，且 E_m->0。lambda^-1 和 gamma^-1 均被 G 外包，故第一条件还使 gamma lambda K_m 至少按正的 m 次幂增长，第三条件自动成立；K_m=o(N) 也成立。

也可用显式保守常数，直接取

\[
b_m=\max\left(1,\left\lfloor
\frac1r\left(\frac{\log m}{16384C_*}\right)^{1/p_\ell}
\right\rfloor-1\right).
\tag{2.11}
\]

这是两层足够小常数乘 log m、三层足够小常数乘 sqrt(log m) 的充分例子；没有声称常数最优。固定参数下它最终满足 (2.4)。

对 (1.9)，取 Z=r(log log m+1)+2、nu_0=1/2、D=rb_m。则 P_0=O((log log m)^8)，log G=O((log log m)^(9+p_ell))，严格小于任何固定正倍数的 log m。概率常数仍不随 Z 增长，因而定理 B 也直接成立。

下面逐项证明引理，特别区分平均方程误差和实际网络误差。

### 有限操作常数审读表

为便于检查 (2.2) 不是把 b 依赖藏进一个常数，列出局部界的一个冗余多项式账本。表中前系数可统一放大到 P_0^4；S=2^(4n+20) 是固定上界，lambda 来自 (2.1)。这些多项式均小于 A 的相应预留因子。

| 被控制量 | 除去所列 m 因子后的一个充分因子 |
|---|---|
| 三层预测同步余项，乘 m | (1+gamma)^4(1+R_0)^4(1+S)^2(1+M_U²)^2 |
| 三层 H 同步余项，乘 m^(3/2) | (1+gamma)^4(1+R_0)^4(1+S)^2(1+M_U²)^2 |
| 两层近不变量单步余项，乘 m³ | (1+gamma)^8(1+R_0)^8(1+S)^3(1+lambda^(-1))^6 |
| 有限记忆二次特征系数的总变差 | (1+D)^4(1+R_0)^4(1+M_U²)^2(K+1)^2 |
| 末端无限几何滤波的参数导数和 | (1+gamma+gamma^(-1))^4(1+D)(1+lambda^(-1))^2 |
| 相对 s 的 Schur 校正 | (1+R_0)^2(1+lambda^(-1))^(n+1)/m |

这些界来自正文给出的有限乘法、resolvent/log 余项和几何和。唯一不是多项式的稳定性因子是平均场的 exp((Z+1)L_D)；不会再出现 exp(exp(cD)) 或 exp(cH_X)。


# 3. 相对谱停止、Gaussian 尾与两层近不变量

## 3.1 参考解的显式正下界

利用 1-(1-u)^d<=du、delta<=1/2，两个标量方程都给出

\[
x_d(\zeta)\ge e^{-nD\zeta},\qquad0\le\zeta\le Z.
\tag{3.1}
\]

两层可直接由 |x'|/x<=4n delta² D/3 得到；三层由

\[
J'(x)=\delta^{-1}(1+x^{n-1})(2-\delta(x+x^n)/2)
\ge3/(2\delta)
\]

得到更强的界，(3.1) 是统一的保守版本。于是 h=x/n、s=x^n 都大于 32lambda，参考输出级步长不超过 delta。

停止条件：H 与 (x/n)I 的相对偏差、s 与 x^n 的相对偏差小于固定小常数（可取 1/64）；三层另取 C 在 I/n 的 1/64 邻域。两层在第一次证明 s 相对误差以前，先只使用 s<=S=2^(4n+20)，由近不变量排除该上界越界。

预测停止在 ||p||<=R_0。因为有效矩阵在标量参考值的相对管道内，

\[
\|I-\gamma J_{\rm true}\|\le1-c\gamma j,
\qquad \|\gamma J_{\rm true}\|\le C\gamma j,
\]

其中 C/c 可取小于 2。实际高阶项在 (2.4) 下小于该余量。因此从 ||p||<=R_0 无法首先越界。这一相对估计避免了用 Lambda/lambda 把预测球放大为 e^(cD)。

## 3.2 Gaussian 事件

两层写 A=W^TW，H=A/m，p=W^Tv，s=||v||²。三层写 C=W^TW/m、H=W^TU^TUW/m、s=||v||²。直接 Gaussian 二阶和四阶矩给出

\[
\mathbb E\|p_0\|^2=1,\quad
\mathbb E\|C_0-I/n\|_F^2=(n+1)/(nm),\quad
\mathbb E(s_0-1)^2=2/m.
\]

三层还有

\[
\mathbb E\|H_0-I/n\|_F^2
=[2(n+1)m+n+3]/(nm^2),
\qquad\Pr(\|U_0\|>8)\le2e^{-3m}.
\]

最后一个界用两个 1/4 球网、标量 Gaussian 尾和并集界得到。所需球网可取 9^m 个点，||U||>8 蕴含某网点双线性形式绝对值>4；由 2*9^(2m)*exp(-8m)<=2exp(-3m) 得到该界。

Markov/Chebyshev 使初始化慢变量误差<=m^(-1/4) 的失败概率 O_n(m^(-1/2))；||p_0||>R_0 的概率<=R_0^(-2)。两层 Schur 补 z_0 条件于 W 是 chi²_(m-n)/m，其均值和方差也给出相同误差控制。全过程只在这一明确高概率事件上作确定性包含；没有假设训练后仍 Gaussian。

## 3.3 两层的精确关系及能量上界

精确有

\[
p^+=p-\gamma(H+sI/m)e+\gamma^2m^{-2}(p^Te)e,
\]

\[
\Delta H=-\gamma m^{-2}(pe^T+ep^T)+\gamma^2s m^{-3}ee^T.
\tag{3.2}
\]

令 z=s-p^TA^{-1}p>0。增广列矩阵 [W,v] 的更新右乘矩阵在 eta||e||<1 时可逆，因此不会漏掉秩损失。精确 Schur 式为

\[
z^+=z\frac{(1-\eta^2\|e\|^2)^2}
{(1-\eta p^TA^{-1}e)^2+\eta^2z e^TA^{-1}e}.
\tag{3.3}
\]

置 Q_p=p^TH^{-2}p，定义

\[
\mathscr I=\log z-\log\det H+2m^{-2}Q_p.
\]

在 H>=lambda I、||p||<=R_0、s<=S 的停止区内，精确 Taylor 余项满足

\[
|\Delta\mathscr I|\le A/m^3.
\tag{3.4}
\]

这里是实际动力学的余项，不是平均 ODE 的边界余项。证明可逐式检查：令

\[
u=\gamma p^TH^{-1}e/m^2,\quad
v=\gamma^2\|e\|^2/m^2,\quad
w=\gamma^2z e^TH^{-1}e/m^3.
\]

由 |u|,|v|,|w|<1/8，使用 |log(1+t)-t|<=t²/(2(1-|t|))。式 (3.3) 给出

\[
\Delta\log z=
[-2\gamma^2\|e\|^2+2\gamma p^TH^{-1}e]/m^2
+O(A/m^3).
\]

矩阵 logdet 展开给出

\[
\Delta\log\det H=-2\gamma p^TH^{-1}e/m^2+O(A/m^3).
\]

冻结 H 展开 p 的平方，再用 resolvent 恒等式控制 H 的变化，得到

\[
\Delta Q_p=-2\gamma p^TH^{-1}e+\gamma^2\|e\|^2+O(A/m).
\]

m^-2 主项严格抵消，得到 (3.4)。所需逆矩阵最多三次、误差项至多八次有界状态因子；(2.2) 的 A 逐项覆盖这些余项和矩阵维数因子。

总更新数<=ZDm²+O(D)，故

\[
|\mathscr I_t-\mathscr I_0|\le A^2/m.
\tag{3.5}
\]

这使 z/det H 相对接近 z_0/det H_0，而不是用 z<=z_0 exp(CZD/lambda) 的双重指数估计。H 的上界使 z 有一个固定上界；

\[
s=z+\frac1m p^TH^{-1}p
\]

以及 R_0²/(m lambda)=o(1) 排除 s 上界越界。随后 H 的相对误差给出

\[
\left|\frac{s}{x_d^n}-1\right|
\le A^3\left(m^{-1/4}+
\frac{\|H-(x_d/n)I\|}{x_d}
+\frac1m\right).
\tag{3.6}
\]

Schur 校正项实际上含 m^-1 lambda^(-n-1)，已被 A 覆盖。不能在不满足该小量条件的 b=m 层继续使用 (3.6)。

## 3.4 三层的控制不产生双重指数

精确递推为

\[
\Delta C=-\gamma m^{-2}(pe^T+ep^T)+\gamma^2t m^{-3}ee^T,
\]

\[
\Delta s=m^{-1}[-2\gamma p^Te+\gamma^2e^THe],
\quad t=\|U^Tv\|^2.
\tag{3.7}
\]

Loewner 恒等式

\[
\Delta(UU^T-vv^T)=\eta^2(\|We\|^2vv^T-UWee^TW^TU^T)
\]

给出在停止前

\[
\|U_t\|^2\le64+S+
\gamma^2\|C\|_{\sup}S(R_0+1)^2(ZD+1)
\le M_U^2.
\tag{3.8}
\]

右侧是 D,R_0,Z 的多项式。令 Z_0=UW，精确有

\[
Z_0^+=Z_0-\gamma v(Ce)^T-\gamma m^{-1}UU^Tv e^T
+\gamma^2m^{-2}v(p^Te)e^T.
\]

相乘得到

\[
\Delta H=m^{-1}\{-\gamma[p(Ce)^T+(Ce)p^T]
+\gamma^2s(Ce)(Ce)^T\}+R_H,
\quad\|R_H\|\le A m^{-3/2}\|e\|.
\tag{3.9}
\]

真实预测满足

\[
p^+=p-\gamma[H+sC+(t/m)I]e+R_p,
\qquad\|R_p\|\le A m^{-1}\|e\|.
\tag{3.10}
\]

这些是整个停止区的包含，所有层同时更新。累计给出 ||C-C_0||<=A²/m、t/m<=A/m。H,s 每访问的变化至多 A/g_3，总变差至多 A²。两层 H 的同类界也成立。

# 4. 对增长记忆一致的原任务表 Abel 证明

本节把旧的“先固定记忆 K”改成 K_m=ceil(m^(1/256))，并付出所有随 K 增长的系数。

## 4.1 冻结块与完整平均

两层冻结 J=H；三层冻结 J=H+sI/n。令 Q=I-gamma J、R=Q^d。停止区内 Q 为正半定收缩，且 ||Q||<=1-gamma lambda。

冻结边界预测的平稳解为

\[
X_i=(I-R)\sum_{j\ge1}R^{j-1}a_{i-j}.
\]

其协方差和块内完整平均为

\[
\Sigma_X=\frac1n(I-R)(I+R)^{-1},
\]

\[
\sum_{k=0}^{d-1}\mathbb E[p_ke_k^T]
=\frac1n(I-R)(2I-\gamma J)^{-1},
\]

\[
\sum_{k=0}^{d-1}\mathbb E[e_ke_k^T]
=\frac2{n\gamma}(I-R)J^{-1}(2I-\gamma J)^{-1}.
\tag{4.1}
\]

证明只使用几何级数与独立球面二阶矩；不是把真实状态条件化后重新假设独立。

两层平均场为

\[
F_{2,d}(H)=-\frac{2\gamma}{n}(I-Q^d)(2I-\gamma H)^{-1}.
\tag{4.2}
\]

三层为

\[
F_{H,d}=-\frac{2\gamma}{n^2}HJ^{-1}(I-Q^d)(2I-\gamma J)^{-1},
\]

\[
F_{s,d}=-\frac{2\gamma s}{n^2}
\operatorname{tr}[J^{-1}(I-Q^d)(2I-\gamma J)^{-1}].
\tag{4.3}
\]

J^-1(I-Q^d)=gamma sum_(k=0)^(d-1)Q^k，因此在 J=0 附近并不存在该平均场的逆矩阵奇点。

由 D(Q^k)[E]=sum Q^j(-gamma E)Q^(k-1-j)，在包含参考管道的凸正半定域上

\[
\operatorname{Lip}(F_{2,d})\le P_0(D+1),
\qquad
\operatorname{Lip}(F_{3,d})\le P_0(D+1)^2.
\tag{4.4}
\]

这就是两种显式充分增长率不同的来源。第二个上界未声称最优。

三层各向同性解中，记 J=kI、H=hI，则由 (4.3) 直接得到 ds/dh=ns/h。初值 h=1/n、s=1 给出 s=(nh)^n；代回并令 x=nh，得到 (1.2)。两层 (4.2) 直接给出 (1.1)。没有在标量化时另加平衡初始化条件。

## 4.2 真实快过程的有限记忆外包

除每遍最初 K_m 个块以外，将真实预测与冻结当前慢状态、仅保留最近 K_m 个原任务的预测相比较。相对谱管道保证旧预测衰减，逐乘积望远镜给出

\[
\|p-p^{[K]}\|
\le A^3\left[
 e^{-\gamma\lambda K/2}
+(K+1)^2/g_\ell
+(K+1)m^{-1/4}
+(K+1)m^{-1/2}
\right].
\tag{4.5}
\]

说明各项来源：

- 旧状态的影响乘以 K 个块收缩，块长至少 1；R_0 和系数总和由 A 支付。
- 最近 K 块内慢变量变化 O(AK/g)，再对 K 项矩阵乘积求和，得到 O(A²K²/g)。
- 三层 C-I/n 初始误差 m^-1/4及其累计误差，逐步付出 Kd 倍；两层没有此项，但统一保留无害。
- 实际预测余项以及三层 H 的 m^-3/2 余项，经有限记忆累计得到剩余项。

所有 d、R_0、lambda、U 的因子被 A^3 覆盖，不在 K 指数中隐藏。

每遍前 K 个块不作平稳化，以真实有界漂移直接支付；其总贡献<=A²rK/g。末端 K<N/4，因此真实末预测的窗口不跨接缝。

## 4.3 中心化特征与显式最大前缀界

有限记忆慢漂移是原任务的二次特征

\[
Z_i^{jk}=a_{i-j}a_{i-k}^T-\mathbf1_{j=k}I/n,
\qquad0\le j,k\le K
\]

的线性组合。只取 i>K；前 K 项置零。按 i 模 K+1 分组后，每组使用不相交的原任务集合。Hilbert 空间二阶最大不等式与 Cauchy 给出

\[
\mathbb E\max_{u\le N}\left\|\sum_{i\le u}Z_i^{jk}\right\|_F^2
\le16(K+1)N.
\tag{4.6}
\]

对所有 (j,k) 求期望并用 Markov，除一个概率<=m^-1/256 的事件外，

\[
\sum_{j,k}\max_{u\le N}\left\|\sum_{i\le u}Z_i^{jk}\right\|_F
\le4(K+1)^{5/2}\sqrt N\,m^{1/256}.
\tag{4.7}
\]

重复 r 遍时，原任务特征逐遍重复，最大前缀至多增加 r+1 倍。没有重抽任务，没有在回访时假定独立。

块内第 k 个预测的任务系数是 Q^k Q^(d(j-1))(I-Q^d)，当前任务系数为 I-Q^k。每个系数范数<=1，导数范数<=c gamma d(K+2)。故慢漂移每个二次特征的系数范数与导数范数分别被 A(K+1)、A(K+1)^2 控制。

停止前慢变量总变差<=A²，故每个系数沿实际路径的总变差<=A^4(K+1)^2。令 S_j 为未加权前缀和，逐样本 Abel 式

\[
\sum_i L_iZ_i=L_uS_u+\sum_i(L_i-L_{i+1})S_i
\]

不要求 L_i 与任务独立。停止后将系数冻结，随机停止前缀也适用同一个界。因此整个平均噪声不超过

\[
A^6(K+1)^8\frac{m^{1/256}}{\sqrt{g_\ell}}.
\tag{4.8}
\]

N/g 的因子 sqrt(Z) 已在 A 内；补概率常数没有因 Z 增长而失控。

## 4.4 Gronwall、误差账本与首次越界

将 (4.5)、初始误差、接缝项、有限宽余项及 (4.8) 相加，停止前慢状态误差不超过

\[
A^8 e^{(Z+1)L_D}a_m,
\quad
 a_m=(K+1)^8\left[m^{-1/4}+
\frac{m^{1/256}}{\sqrt{g_\ell}}+m^{-1/2}\right]
+e^{-\gamma\lambda K/2}.
\tag{4.9}
\]

式中的 a_m 只是误差名称，与阈值 a 无关。采用相对谱管道、能量关系和 C 控制，至多再付出 A^4。积分以已完成的访问块作账；未完成的最后一个块按 A/g 支付。若首次越界发生在块内，该块全部更新的变化也至多 A/g，不足以穿过已关闭的相对余量。原理想慢解严格位于管道内部，(2.4) 使 (4.9) 小于其相对余量，故它不能是首次越界原因；第 3 节已排除预测与辅助能量越界。

K=ceil(m^(1/256)) 时，最差的显式代数幂为

\[
-\frac14+\frac8{256}=-\frac7{32},
\]

三层中心化项则为

\[
-\frac12+\frac9{256}=-\frac{119}{256}.
\]

均严格小于 -1/8。精确有理证书记录了这一幂次余量，但概率证明来自 (4.6)—(4.8)。

余下 A 的因子、终点冻结和相对归一化由 G=A^20 exp((Z+1)L_D) 覆盖。因此 (2.5)—(2.6) 对完整历史成立，Gaussian 截取之外的质量已在补概率中。

# 5. 真实末预测与增长 probe

## 5.1 末预测的相对尺度

冻结末端标量状态的系数与其慢状态导数满足

\[
\sum_{j\ge0}\|D[(I-R)R^j]\|
\le c d[(1-\|R\|)^{-1}+(1-\|R\|)^{-2}]
\le A.
\]

因此无需为末端参数替换再乘 K²；可以将 (4.9) 直接传给末端滤波。初始及上遍的全部影响以 exp(-gamma lambda K/2) 控制，得到 p_X-Y_X^(m) 的确定性小量。

因为 1-R_X>=delta varphi_X 且 varphi_X 下界为 exp(-cDZ) 的固定倍数，所以 v_X^(-1/2)<=A。将其计入 A 后得到 (2.8) 所要求的终点相对尺度。

## 5.2 增长的真实 probe 不使用 exp(H_X) 型估计

H_X<=A，实际上 H_X<=c exp(cDZ)。在 probe 中另设相同类型的正定谱管道与预测球。两层真实 Delta(K/m) 的每步界是 A/m²；三层相应界是 A/m，加上已明确控制的 C、U 余项。H_X 步总变化及同步高阶余项均趋零。

写理想残差为 c_X^k(Y_X-q)。真实递推与之相减后，使用稳定几何和

\[
\sum_{j\ge0}c_X^j=(\beta\varphi_X)^{-1}\le A,
\]

而不是对长度 H_X 使用一般的 exp(c H_X) Gronwall。把实际 kernel 变化、历史终点误差和同步高阶项逐项代入，至多再产生 A^4 因子。因此

\[
\max_{k\le H_X}\|p_{X,k}-q-c_X^k(Y_X-q)\|
\le A^{20}e^{(Z+1)L_D}m^{-1/8}\sqrt{v_X}.
\]

H_X 的定义使理想残差至多 a²/32<a/4；误差小于 a/4 时实际已命中。能量和预测不能先于此时越界，所以该估计作用于真实 probe，而非已假设成功的轨道。

这完成定量引理。没有用平均 ODE 的 O(d^-2) 余项支付实际网络误差。

---

# 6. 平均方程的边界信息及其合法使用

为使本报告自包含，记录所用的确定性边界式。置 y=delta varphi_d，可将两式写成

\[
\zeta=\int_y^\delta\frac{w(u)}{1-(1-u)^d}\,du,
\]

w(0)=C_ell，w 正、非增、Lipschitz。两层

\[
w_2(u)=\frac1{n\delta^2}(1-u/2).
\]

三层以 u=delta(x+x^n)/2 参数化，

\[
w_3(u)=\frac4{\delta^2}
\frac{(1+x^{n-1})(1-u/2)}{1+nx^{n-1}}.
\]

令 W(y)=int_0^y w，R=(1-y)^d。统一有

\[
\zeta-\zeta_*=-W(y)-\frac Cd\log(1-R)+E_d(y),
\qquad -C_0/d^2\le E_d(y)\le0.
\tag{6.1}
\]

C_0 可取 4C+2L+2C/delta，其中 L 为 w 的 Lipschitz 界。证明先精确积分常数权重项，再用 |w(u)-C|<=Lu 和 int_0^infty v/(exp(v)-1)dv<=2 控制；u 与 -log(1-u) 的替换余项用 u²/(2(1-u))。这一证明对下限 y 一致，允许 y 指数小。

于是当 zeta>=zeta_*+eta_0，eta_0>0 固定时，统一有

\[
\varepsilon_d:=1-R_d
=e^{-d(\zeta-\zeta_*)/C}(1+O(1/d)),
\]

\[
\delta\varphi_d=\frac1d e^{-d(\zeta-\zeta_*)/C}(1+O(1/d)).
\tag{6.2}
\]

该一致性也允许 zeta 随 m 增长。误差 O(1/d) 只属于标量参考曲线；实际网络另外使用第 2 节的 E_m。

在边界窗口 zeta=zeta_*+t/d+o(1/d) 时，

\[
d\delta\varphi_d\to\log(1+e^{-t/C}),
\quad R_d\to(1+e^{-t/C})^{-1}.
\tag{6.3}
\]

因此本轮的显式增长类也把旧边界 profile 接到了原网络，而不再仅是存在未指定对角门槛。

# 7. 严格超临界的真实能力和等待时间

本节假设 nu>zeta_*，或使用定理 B 的 nu_m->infinity。把 (6.2) 的 zeta_X 保留为实际 N/g 的确定值。

## 7.1 固定预算与无条件尾贡献

由滤波的精确二阶矩

\[
\mathbb E\|Y_X^{(m)}\|^2
=v_X(1-R_X^{2N})\le v_X\to0,
\]

以及第 2 节的真实 probe 包含，对每个固定 B，

\[
\max_{0\le j\le B}\|p_{X,j}\|\to0
\quad\text{依概率}.
\]

因为 a<1，

\[
\Pr(\tau_S\le B)+\Pr(\tau_L\le B)\to0,
\quad\Pr(D_B=0)\to1,
\quad\boxed{\Delta_B\to0.}
\tag{7.1}
\]

两侧时刻零损失均趋于 1/2，不存在把偶然初始成功当作学习的问题。更一般地，任意 u>0，

\[
\Pr(\tau_X\le B,\ \ell_q(p_{X,0})>\epsilon+u)\to0.
\]

还可给出固定预算的显式概率界。记 q_m 为 (2.5) 右侧。若 H_X>=B 且

\[
2B\beta\varphi_X+E_m\sqrt{v_X}\le(1-a)/4,
\]

则由 ||Y_X||² 的精确期望和 Markov，

\[
\Pr(\tau_X\le B)\le q_m+\frac{16v_X}{(1-a)^2}.
\tag{7.1a}
\]

在两侧条件都成立时，共同好事件给出

\[
\boxed{|\Delta_B|\le B\left[q_m+
\frac{16(v_S+v_L)}{(1-a)^2}\right].}
\tag{7.1b}
\]

证明用 ||q+c_X^k(Y_X-q)||<=||Y_X||+2B beta varphi_X。若 ||Y_X||<=(1-a)/4，真实预测范数小于 (1-a)/2，整个前缀都不可能命中。

所有异常 Gaussian 状态和潜在负贡献均由 q_m 及 |D_B|<=B 计入；没有仅证明高概率子区域的条件期望。

## 7.2 实际 first hit 大概率有限，且有定量尺度

令 L_a=log(1/a)>0。理想首达为

\[
T_X=\min\{j\ge0:c_X^j\|Y_X-q\|\le a\}.
\]

高概率下 ||Y_X-q|| 接近 1，故它与 a 有固定距离。利用 (2.8)，实际命中被阈值 a+E_m sqrt(v_X) 与 a-E_m sqrt(v_X) 的理想首达夹住；这是整个前缀的比较，包含时刻零。于是

\[
\boxed{\beta\varphi_X\tau_X\to L_a\quad\text{依概率}.}
\tag{7.2}
\]

E_m<a/4 时，第 2 节的共同好事件已经保证两侧在各自 H_X 前命中，故 P(tau_S<infinity,tau_L<infinity)>=1-q_m。结合 (7.1a)，P(0<tau_S<infinity,0<tau_L<infinity)->1，但两条 tau 都趋于 infinity。以下比值和标准化量在这个事件上定义；在余集上赋任意固定值，其概率趋零，不改变所述概率极限。

由 (6.2)，

\[
\tau_X\sim\frac{\delta d_X}{\beta}L_a
\exp\left[\frac{d_X(\zeta_X-\zeta_*)}{C}\right]
\quad\text{依概率}.
\tag{7.3}
\]

在配对日程中 d_S zeta_S=d_L zeta_L，故精确消去实际 N/g，得到

\[
\boxed{
 e^{-b(r-1)\zeta_*/C}\frac{\tau_S}{\tau_L}\to\frac1r.
}
\tag{7.4}
\]

这不要求 b(N/g-nu)->0。未截断更慢的概率趋于 1，但固定 B 的正截断差概率趋于 0，二者不能混用。没有据此断言 E tau 的收敛或有限性。

## 7.3 新的非退化预测与命中时间波动

令 epsilon_X=1-R_X。严格超临界有 epsilon_S/epsilon_L->0。共用任务表的精确交叉协方差为

\[
\mathbb E[Y_SY_L^T]
=\frac{(1-R_S)(1-R_L)}{n(1-R_SR_L)}
[1-(R_SR_L)^N]I.
\tag{7.5}
\]

本轮增长条件保证 N epsilon_S->infinity。边界遗漏权重趋零；标准化后的每个单任务权重最大值趋零。对任意线性组合，逐项展开球面任务的特征函数到二阶，三阶总余项由最大权重乘平方和控制而趋零。因此不需额外随机模拟或条件独立假设，

\[
\boxed{
\left(\frac{p_S}{\sqrt{v_S}},\frac{p_L}{\sqrt{v_L}}\right)
\Rightarrow (G_S,G_L),
\quad G_S,G_L\text{独立 }N(0,I/n).
}
\tag{7.6}
\]

独立是弱极限结论；有限 m 的两侧仍使用同一任务表。这里没有额外声称实际网络未截断二阶矩收敛：异常初始化只被概率控制，而滤波参考量的矩是精确计算的。交叉相关趋零来自

\[
\frac{\sqrt{(1-R_S^2)(1-R_L^2)}}{1-R_SR_L}
\sim\frac{2\sqrt{\epsilon_S\epsilon_L}}{\epsilon_S+\epsilon_L}\to0.
\]

第 2 节的相对末预测误差保证实际网络也有这个极限。再利用

\[
\log\|q-p\|=-q^Tp+O(\|p\|^2),
\qquad \beta\varphi_X/\sqrt{v_X}\to0,
\]

以及相对于 sqrt(v_X) 的增长 probe 误差，得到

\[
\boxed{
\left(
\frac{\beta\varphi_S\tau_S-L_a}{\sqrt{v_S}},
\frac{\beta\varphi_L\tau_L-L_a}{\sqrt{v_L}}
\right)
\Rightarrow(N_S,N_L),
}
\tag{7.7}
\]

其中 N_S,N_L 独立 N(0,1/n)。这描述的是实际整数首次命中；取整误差乘 beta varphi 后小于 beta varphi，除以 sqrt(v_X) 仍趋零。

# 8. b=m 后不能外推的部分，以及一个真正闭合的新层

## 8.1 必要条件不是 kernel 非塌缩定理

对两层 Z=W、三层 Z=UW，始终有

\[
p=Z^Tv,\quad H=Z^TZ/m,\quad
\boxed{\|p\|^2\le ms\|H\|.}
\tag{8.1}
\]

若要求旧相对关系 H~(x/n)I、s~x^n，并要求非零末预测，则必须 mx^(n+1) 不趋零。边界 x~1/b 时，b=m 不满足这一条件。但这只排除了“所有旧相对关系同时成立”，并没有排除 mathcal P->0。

两层有精确分解

\[
s=z+\frac1m p^TH^{-1}p.
\tag{8.2}
\]

当旧的 z~n^n det H 不再支配第二项时，真实 s 可以改变尺度而 kernel 仍趋零。静态可行例：取 H=hI、||p||=1、z=n^n h^n（m>=n+1 时通过 v 的正交分量实现），则

\[
s=n^n h^n+\frac1{mh},\quad
K/m=\left(h+\frac{n^n h^n}{m}+\frac1{m^2h}\right)I.
\tag{8.3}
\]

h=m^-a、1/(n+1)<a<=1 时，旧的 s~(nh)^n 失败，但 K/m 仍趋零。该例不声称是 Gaussian 历史实际产生的状态。

## 8.2 两层：小 kernel 加紧预测足以冻结真实固定预算

**定理 C（条件但精确的转移引理）。** 对任意两层入口状态序列，若 p_0=O_P(1)、kappa_0=K_0/m->0 依概率，probe 步长 chi/m，则对每个固定 B，

\[
\max_{j\le B}\|p_j-p_0\|\to0.
\tag{8.4}
\]

没有要求入口是 Gaussian 或满足旧能量关系。因而任何将来证明的原 Gaussian kernel 塌缩定理，只要同时给出预测紧性，就能接上真实固定预算。

证明直接使用两层精确式。在 ||p||<=R、||kappa||<=1/(2chi) 内，

\[
\|\Delta\kappa\|\le C_R(1+\|\kappa\|)/m^2,
\quad
\|\Delta p\|\le C_R(\|\kappa\|+m^{-2}).
\]

残差递推的线性部分为非扩张正半定收缩，高阶因子为 1+O_R(m^-2)。逐步归纳给出固定 B 的结论。更一般，若随机入口满足

\[
B_m\|\kappa_0\|+B_m^2/m^2\to0,
\tag{8.5}
\]

则同一证明给出 B_m 步内的预测冻结。该条件是充分条件，不是最优预算尺度。

## 8.3 b=m 的有限能量入口：一个闭合的真实动态层

**定理 D（入口层定理）。** 两层在某历史入口有联合收敛的约化状态

\[
(A_m,p_m,s_m)\to(A,p,s),\quad
A=W^TW,\quad p=W^Tv,\quad s=\|v\|^2,
\]

并且入口能量 tr A_m+s_m 紧。接着使用 eta=gamma/m、每块 m 次更新，考察任意固定数量的任务块。任务可相关、可重访，且与入口联合分布任意。按连续时间 t=gamma*k/m，真实约化路径与同一实际有限任务列表驱动的下列 ODE 之差趋零；若入口与该有限任务列表联合弱收敛，则相应路径分布也收敛：

\[
\dot p=-(A+sI)(p-a),
\]

\[
\dot A=-(pe^T+ep^T),\qquad
\dot s=-2p^Te,
\quad e=p-a.
\tag{8.6}
\]

每块时长 gamma。这是由精确同步 GD 证明的极限，不是把历史从一开始替换成梯度流。它只在明确的有限能量入口层使用。

证明：精确约化更新是 (8.6) 的显式 Euler 步长 eta 加 O(eta²) 项。令 E=tr A+s；真实可行状态满足 ||p||<=E/2。连续式给出

\[
\dot E=-4p^T(p-a)\le1.
\]

可行性在连续系统中也保持：将增广 Gram 矩阵 [[A,p],[p^T,s]] 分解为至多 n+1 维的真实参数，运行其梯度流便得到 (8.6)；唯一性保证这是同一个约化解，因而 A 始终半正定。于是任意有限时域 E<=E_0+t。离散式有

\[
E^+\le E+\eta+\eta^2E(E/2+1)^2.
\]

以 E_0+T+1 作停止界，可排除越界。向量场在该紧域 Lipschitz，单步截断误差为 O(eta²)，有限时域 Gronwall 给出 O(1/m) 加入口误差。对随机紧入口先截尾再移除截尾，得到概率版本。没有要求未来任务重新独立。

此层内 K/m=(A+sI)/m->0；固定 B probe 冻结，而 O(m) 步 probe 有非平凡极限。具体取 A_0=I、||p_0||=1、s_0=n+1，可由 m>=n+1 的真实参数实现。连续式保持

\[
s-\operatorname{tr}A=1,
\]

所以 s>=1、K>=I，任意单位 query 的残差满足 ||e(t)||<=e^-t||e(0)||。因此 O(m) 个真实 probe 步足够拟合，而任意固定 B 只能保留时刻零的成功事件，不能使一个固定正损失余量跨过阈值。这是条件能量层中的完整例子；没有证明原 Gaussian 重访历史必然到达该入口。

# 9. 三个必要坐标及普适性的边界

不能用单一 N/g 或单一 bK 完整描述边界后的模型。至少应同时记录：

\[
\Theta=d(\zeta-\zeta_*)/C,
\quad\mathcal M=N(1-R),
\quad\mathcal E=\frac{m x^{n+1}}{v}.
\tag{9.1}
\]

Theta 描述有限块边界的符号和距离；M 描述可用任务数量相对于快过程记忆长度；E 是完整旧相对能量和标准化预测同时可行的必要尺度。

严格超临界，v~(1-R)/2，x~const*(1-R)/d，故

\[
\mathcal M\asymp N e^{-d(\zeta-\zeta_*)/C},\qquad
\mathcal E\asymp\frac{m}{d^{n+1}}
 e^{-nd(\zeta-\zeta_*)/C}.
\tag{9.2}
\]

本轮显式增长类使两者均趋于 infinity，并且更强的实际误差条件 (2.4) 成立。它们单独不是充分条件。

若 R_m->1 但 N_m(1-R_m)->0，冻结快链满足

\[
\|X_N-X_0\|\le N(1-R)(\|X_0\|+1)\to0.
\]

此时有限链保留初值，不能用方差趋零的平稳解替代。这是平稳化论证的真实反例，不是原 Gaussian 历史不塌缩的证明。

b=m 在边界层违反 mx^(n+1) 的非零预测必要条件；在严格超临界使用旧指数曲线还会使记忆条件失效。它要求新的动态层分析。定理 D 给出了一个可能入口后的闭合系统，但进入概率与入口分布仍未证。

# 10. 与旧成果的精确差异、已证与未证

## 已证的新内容

- 用实际有限宽误差取代未指定的 M_j：两层 b=o(log m)，三层 b=o(sqrt(log m)) 的全 Gaussian 原重访充分定理。
- 对固定 nu 的显式例子，以及 b=floor(log log m)、N=floor(g log log m) 的超临界无界访问例子。
- 停止区、原任务 Abel、同步高阶余项、相对矩阵、相对预测尺度、增长 probe 的统一包含。
- 超临界实际 first hit 大概率有限而发散，等待时间配对指数比，以及标准化末预测和 first hit 的非退化联合 Gaussian 波动。
- 两层小 kernel 加紧预测的真实冻结转移引理。
- b=m 在有限约化能量入口下的真实连续层极限及 O(m) probe 恢复例子。

## 没有声称

- 上述充分增长率是最优或必要条件。
- 任意 b_m->infinity、特别是 b_m=m 的 Gaussian 普适塌缩。
- 原 Gaussian 历史必然进入定理 D 的有限能量层。
- 固定宽度无限历史与联合极限相同。
- 未截断等待时间的期望收敛。
- 四层、八层长期闭合或原八层宽度 128 的符号。
- 旧 ReLU 总体符号已决定。

本轮未重做深层旧反例，也没有将第一步均值乘历史长度。没有发现必须推翻旧固定块或旧对角定理的代数错误；本轮新增的是对其常数依赖的量化和显式联合路径。旧的平均 ODE O(d^-2) 与新网络误差 Gm^-1/8 在报告中始终分开。

# 11. 核验与引用范围

本报告全部数学主张由正文推导。四份新证书只检查有限恒等式、精确余项抵消的代数、幂次账本、滤波 covariance 和新入口层等式；不生成训练数据，不替代概率证明。

运行 `python verify_all.py`，只使用 Python 标准库；它在临时目录重建证书并逐字节核对，不覆盖交付证书。不应使用 `python -O`。

旧包 SHA256 仅作不改写核对：

- phase v2: `e6125f5e04dc43134e8457c3f9d4c22c71f9a311b1a0a1de7233a6c40221091f`
- 初始联合尺度包: `d1070491e2e2743e7674ac5807d2b4b132e74925df06a5200da61a01be734baf`

文件与证书的实际重建情况另见 REBUILD_STATUS.md。
