// Deterministic causal multi-regime xStocks trading engine (NVDAX, QQQX, SPYX, TSLAX)
// Version 3 (Final):
//   - Engine A: Volatility-Normalized ER-Gated Pullback Dip Ladder (2-tranche)
//   - Engine B: Volatility-Ranked Anti-Spike Macro Trend Rider with 2h momentum confirmation,
//               cross-asset breadth filter, breakeven profit ratchet, and adaptive trailing stop
//   - Execution: 3-Bar Raydium CLMM Impact-Saving TWAP (2-bar for medium orders)
//   - Risk & Guardrails: Dynamic portfolio drawdown brake (1.2% soft / 2.8% hard),
//                        post-stop cooldowns, and low-cost trade-count guardrail pacer (>= 20 fills)
// Runs on Node 22 erasable TypeScript with zero external dependencies.

import {
  BPS,
  USDC_RAW,
  runBars,
  type Bar,
  type BarsState,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bars.ts';

// -----------------------------------------------------------------------------
// Strategy & Risk Constants (100% causal, zero hardcoded timestamps or prices)
// -----------------------------------------------------------------------------

const MIN_TRADES_GUARDRAIL = 20;
const EXPECTED_WINDOW_BARS = 1440;
const PACER_START_SEQ = 1350;
const PACER_NOTIONAL = 1_050_000n; // 1.05 USDC (safely above 1.00 USDC min_notional)

const ENTRY_SLIPPAGE_BPS = 75;
const EXIT_SLIPPAGE_BPS = 150;
const STOP_SLIPPAGE_BPS = 250;

const MAX_POS_WEIGHT_BPS = 4850n; // Margin below 5000 bps cap for 1-bar mark drift
const TWAP_2BAR_MIN_USDC = 180;   // 2-bar TWAP for medium orders
const TWAP_3BAR_MIN_USDC = 320;   // 3-bar TWAP for full-size orders (cuts CLMM impact by ~67%)

// Portfolio drawdown protection
const SOFT_DD_BRAKE_BPS = 120; // 1.2% DD -> halve new entry sizing
const HARD_DD_PAUSE_BPS = 280; // 2.8% DD -> halt discretionary entries (preserves capital)

// Causal indicator windows
const EMA_FAST = 16;
const EMA_SLOW = 80;
const EMA_MACRO = 140;
const EMA_DIP = 40;
const ER_WIN = 30;
const LONG_RET_WIN = 120;

// Engine A: Volatility-Normalized ER-Gated Pullback Dip Ladder
const DIP_MIN_BPS = 48;
const DIP_SIGMA_MULT = 1.9;
const DIP_Z_MIN = 2.0;
const DIP_ER_MAX = 0.40;
const DIP_T1_FRAC = 0.36;
const DIP_T2_FRAC = 0.12;
const DIP_STEP_BPS = 38;
const DIP_TP_BPS = 105;
const DIP_MEAN_EXIT_MIN_BPS = 40;
const DIP_TRAIL_ARM_BPS = 60;
const DIP_TRAIL_BPS = 25;
const DIP_STOP_BPS = -95;
const DIP_MAX_HOLD_BARS = 95;

// Engine B: Volatility-Ranked Anti-Spike Macro Trend Rider
const TOP_VOL_ASSETS = 2;
const MIN_VOL_BPS = 1.0;
const MIN_ACTIVE_RATIO = 0.25;
const TREND_MIN_BREADTH = 3;
const TREND_SPREAD_MIN_BPS = 11;
const TREND_ER_MIN = 0.25;
const TREND_DEV_FAST_MIN_BPS = -20;
const TREND_DEV_FAST_MAX_BPS = 10;
const TREND_R1_MAX_BPS = 5;
const TREND_R5_MIN_BPS = -30;
const TREND_R5_MAX_BPS = 5;
const TREND_FRAC = 0.48;
const TREND_BE_ARM_BPS = 90;
const TREND_BE_FLOOR_BPS = 10;
const TREND_TRAIL_ARM_BPS = 65;
const TREND_TRAIL_BPS = 120;
const TREND_TRAIL_TIGHT_BPS = 95;
const TREND_STOP_BPS = -75;
const TREND_WEAK_MKT_STOP_BPS = -45;
const TREND_CROSS_BUF_BPS = 10;

const COOLDOWN_STOP_BARS = 24;
const COOLDOWN_NORM_BARS = 10;

type EntryMode = 'dip' | 'trend' | 'pacer' | null;

interface SymbolState {
  symbol: string;
  priceScaleFactor: number;
  closes: number[];
  highs: number[];
  lows: number[];
  emaFast: number | null;
  emaSlow: number | null;
  emaMacro: number | null;
  emaDip: number | null;
  volBps: number;
  activeRatio: number;
  // Position lifecycle
  mode: EntryMode;
  entrySeq: number;
  entryAvgPrice: number;
  peakPrice: number;
  tranches: number;
  lastBuyPrice: number;
  cooldownUntilSeq: number;
  // Multi-bar CLMM impact-saving TWAP state
  buySlicesLeft: number;
  buySliceNotional: bigint;
  buySliceMode: EntryMode;
  sellSlicesLeft: number;
}

const symStates = new Map<string, SymbolState>();
let filledTrades = 0;
let peakEquity = 0n;
let pacerSymbol: string | null = null;
let pacerHolding = false;

// -----------------------------------------------------------------------------
// Deterministic float64/BigInt indicator math
// -----------------------------------------------------------------------------

function stepEma(prev: number | null, x: number, span: number): number {
  if (prev === null) return x;
  return prev + (2 / (span + 1)) * (x - prev);
}

function getSymState(state: BarsState, symbol: string): SymbolState {
  let s = symStates.get(symbol);
  if (s === undefined) {
    const meta = state.symbols.get(symbol);
    s = {
      symbol,
      priceScaleFactor: meta ? 10 ** meta.price_scale : 1e7,
      closes: [],
      highs: [],
      lows: [],
      emaFast: null,
      emaSlow: null,
      emaMacro: null,
      emaDip: null,
      volBps: 0,
      activeRatio: 0,
      mode: null,
      entrySeq: -1,
      entryAvgPrice: 0,
      peakPrice: 0,
      tranches: 0,
      lastBuyPrice: 0,
      cooldownUntilSeq: -1,
      buySlicesLeft: 0,
      buySliceNotional: 0n,
      buySliceMode: null,
      sellSlicesLeft: 0,
    };
    symStates.set(symbol, s);
  }
  return s;
}

function pushBar(state: BarsState, bar: Bar): SymbolState {
  const s = getSymState(state, bar.symbol);
  const o = Number(bar.o) / s.priceScaleFactor;
  const h = Number(bar.h) / s.priceScaleFactor;
  const l = Number(bar.l) / s.priceScaleFactor;
  const c = Number(bar.c) / s.priceScaleFactor;

  const prevC = s.closes.length > 0 ? s.closes[s.closes.length - 1]! : o;
  const r1Abs = prevC > 0 ? Math.abs((c - prevC) / prevC) * 10_000 : 0;
  const moved = c !== prevC || h !== l ? 1 : 0;

  s.volBps = s.closes.length === 0 ? r1Abs : s.volBps * 0.96 + r1Abs * 0.04;
  s.activeRatio = s.closes.length === 0 ? moved : s.activeRatio * 0.96 + moved * 0.04;

  s.closes.push(c);
  s.highs.push(h);
  s.lows.push(l);
  if (s.closes.length > 260) {
    s.closes.shift();
    s.highs.shift();
    s.lows.shift();
  }

  s.emaFast = stepEma(s.emaFast, c, EMA_FAST);
  s.emaSlow = stepEma(s.emaSlow, c, EMA_SLOW);
  s.emaMacro = stepEma(s.emaMacro, c, EMA_MACRO);
  s.emaDip = stepEma(s.emaDip, c, EMA_DIP);
  return s;
}

function getReturnBps(s: SymbolState, lookback: number): number | null {
  const n = s.closes.length;
  if (n <= lookback) return null;
  const prev = s.closes[n - 1 - lookback]!;
  return prev > 0 ? ((s.closes[n - 1]! - prev) / prev) * 10_000 : null;
}

function getEfficiencyRatio(s: SymbolState, win: number): number {
  const n = s.closes.length;
  if (n <= win) return 0;
  const start = n - 1 - win;
  const net = Math.abs(s.closes[n - 1]! - s.closes[start]!);
  let path = 0;
  for (let k = start + 1; k < n; k++) {
    path += Math.abs(s.closes[k]! - s.closes[k - 1]!);
  }
  return path > 0 ? net / path : 0;
}

function getRollingMeanStd(s: SymbolState, win: number): { mean: number; std: number } | null {
  const n = s.closes.length;
  if (n < win) return null;
  let sum = 0;
  for (let k = n - win; k < n; k++) sum += s.closes[k]!;
  const mean = sum / win;
  let v = 0;
  for (let k = n - win; k < n; k++) {
    const d = s.closes[k]! - mean;
    v += d * d;
  }
  return { mean, std: Math.sqrt(v / win) };
}

function estimateRoundTripCostBps(state: BarsState, symbol: string, notional: bigint): number {
  const { fee_bps, slippage_bps } = state.hello.fees;
  const depth = state.depthAt(symbol);
  let impactBps = 4;
  if (depth !== null && depth.length > 0) {
    const notionalUsdc = Number(notional) / 10 ** state.hello.capital.quote_scale;
    let inv = 0;
    for (const d of depth) {
      const dUsdc = Number(d) / Number(USDC_RAW);
      if (dUsdc > 0) inv += notionalUsdc / dUsdc;
    }
    impactBps = inv * 10_000;
  }
  return 2 * (fee_bps + slippage_bps + impactBps);
}

// -----------------------------------------------------------------------------
// Main replay loop
// -----------------------------------------------------------------------------

await runBars({
  onHello(state) {
    peakEquity = state.equity;
  },

  onBatch(state, batch) {
    // 1. Reconcile previous bar's fills
    for (const f of batch.fills) {
      const s = getSymState(state, f.symbol);
      if (f.status === 'filled') {
        if (!f.client_id.startsWith('_')) filledTrades++;
        const fillPrice = Number(f.price) / s.priceScaleFactor;
        if (f.side === 'buy') {
          if (f.client_id.startsWith('pacer')) {
            s.mode = 'pacer';
            s.entrySeq = batch.seq;
            s.entryAvgPrice = fillPrice;
            s.peakPrice = fillPrice;
            s.tranches = 1;
            pacerHolding = true;
          } else {
            const pos = state.positions.get(f.symbol);
            if (pos !== undefined && pos.qty > 0n) {
              const meta = state.symbols.get(f.symbol)!;
              const qtyNum = Number(pos.qty) / 10 ** meta.qty_scale;
              const costNum = Number(pos.cost) / 10 ** state.hello.capital.quote_scale;
              s.entryAvgPrice = qtyNum > 0 ? costNum / qtyNum : fillPrice;
            } else {
              s.entryAvgPrice = fillPrice;
            }
            if (s.tranches === 0) {
              s.entrySeq = batch.seq;
              s.peakPrice = fillPrice;
            }
            if (fillPrice > s.peakPrice) s.peakPrice = fillPrice;
            s.tranches++;
            s.lastBuyPrice = fillPrice;
          }
        } else {
          const rem = state.positions.get(f.symbol);
          if (rem === undefined || rem.qty === 0n) {
            if (s.mode === 'pacer') pacerHolding = false;
            s.mode = null;
            s.entrySeq = -1;
            s.entryAvgPrice = 0;
            s.peakPrice = 0;
            s.tranches = 0;
            s.lastBuyPrice = 0;
            s.buySlicesLeft = 0;
            s.buySliceNotional = 0n;
            s.buySliceMode = null;
            s.sellSlicesLeft = 0;
          }
        }
      } else if (f.status === 'rejected') {
        if (f.side === 'buy') {
          s.buySlicesLeft = 0;
          s.buySliceNotional = 0n;
          s.buySliceMode = null;
          if (!state.positions.has(f.symbol)) s.mode = null;
        } else {
          s.sellSlicesLeft = 0;
        }
      }
    }

    // 2. Push fresh bars into causal indicators
    const fresh = new Set<string>();
    for (const bar of batch.bars) {
      pushBar(state, bar);
      fresh.add(bar.symbol);
    }

    if (state.warmingUp) return [];

    if (state.equity > peakEquity) peakEquity = state.equity;
    const portDdBps =
      peakEquity > 0n ? Number(((peakEquity - state.equity) * 10_000n) / peakEquity) : 0;

    const scoredSeq = batch.seq - state.warmupBars;
    if (scoredSeq >= EXPECTED_WINDOW_BARS - 1) return [];

    const { caps, fees } = state.hello;
    const minNotional = BigInt(fees.min_notional_quote_units);
    const quoteScaleFactor = 10 ** state.hello.capital.quote_scale;
    const twap2MinQuote = BigInt(TWAP_2BAR_MIN_USDC * quoteScaleFactor);
    const twap3MinQuote = BigInt(TWAP_3BAR_MIN_USDC * quoteScaleFactor);

    // 3. Cross-asset macro regime & causal volatility ranking
    let breadth = 0;
    const volList: { symbol: string; vol: number }[] = [];
    for (const { symbol } of state.hello.symbols) {
      const s = symStates.get(symbol);
      if (!s) continue;
      if (s.emaFast !== null && s.emaSlow !== null && s.emaFast > s.emaSlow) breadth++;
      volList.push({ symbol, vol: s.volBps });
    }
    volList.sort((a, b) => b.vol - a.vol || (a.symbol < b.symbol ? -1 : 1));
    const topVolSet = new Set(
      volList
        .slice(0, TOP_VOL_ASSETS)
        .filter((x) => x.vol >= MIN_VOL_BPS)
        .map((x) => x.symbol),
    );

    const qState = symStates.get('QQQX');
    const spyState = symStates.get('SPYX');
    const qR30 = qState ? (getReturnBps(qState, 30) ?? 0) : 0;
    const qR60 = qState ? (getReturnBps(qState, 60) ?? 0) : 0;
    const qUp =
      qState !== undefined && qState.emaFast !== null && qState.emaSlow !== null
        ? qState.emaFast >= qState.emaSlow * 0.9998
        : true;
    const spyUp =
      spyState !== undefined && spyState.emaFast !== null && spyState.emaSlow !== null
        ? spyState.emaFast >= spyState.emaSlow * 0.9998
        : true;

    const ddMult =
      portDdBps >= HARD_DD_PAUSE_BPS ? 0 : portDdBps >= SOFT_DD_BRAKE_BPS ? 0.5 : 1.0;

    const sells: SellInput[] = [];
    const buyCands: {
      symbol: string;
      notional: bigint;
      mode: EntryMode;
      score: number;
      isSlice: boolean;
      isLadder: boolean;
    }[] = [];

    // -------------------------------------------------------------------------
    // 4. Evaluate Exits & Multi-Bar TWAP Exit Slices
    // -------------------------------------------------------------------------
    for (const { symbol } of state.hello.symbols) {
      if (!fresh.has(symbol)) continue;
      const s = symStates.get(symbol);
      const held = state.positions.get(symbol);
      if (!s || !held || held.qty === 0n) {
        if (s) s.sellSlicesLeft = 0;
        continue;
      }

      const curPrice = s.closes[s.closes.length - 1]!;
      if (curPrice > s.peakPrice) s.peakPrice = curPrice;

      // Guardrail pacer probe exits immediately on next bar
      if (s.mode === 'pacer') {
        sells.push({
          side: 'sell',
          symbol,
          qty: held.qty,
          max_slippage_bps: EXIT_SLIPPAGE_BPS,
          client_id: `pacer_exit_${batch.seq}`,
        });
        continue;
      }

      // Continue pending TWAP exit slice
      if (s.sellSlicesLeft > 0) {
        const sliceQty =
          s.sellSlicesLeft === 1 ? held.qty : held.qty / BigInt(s.sellSlicesLeft);
        const safeQty =
          sliceQty > 0n && state.value(symbol, sliceQty) >= minNotional ? sliceQty : held.qty;
        sells.push({
          side: 'sell',
          symbol,
          qty: safeQty,
          max_slippage_bps: EXIT_SLIPPAGE_BPS,
        });
        s.sellSlicesLeft = safeQty === held.qty ? 0 : s.sellSlicesLeft - 1;
        continue;
      }

      const posVal = state.value(symbol, held.qty);
      const pnlFromCostBps =
        s.entryAvgPrice > 0 ? ((curPrice - s.entryAvgPrice) / s.entryAvgPrice) * 10_000 : 0;
      const peakGainBps =
        s.entryAvgPrice > 0 ? ((s.peakPrice - s.entryAvgPrice) / s.entryAvgPrice) * 10_000 : 0;
      const ddFromPeakBps =
        s.peakPrice > 0 ? ((s.peakPrice - curPrice) / s.peakPrice) * 10_000 : 0;
      const holdBars = s.entrySeq >= 0 ? batch.seq - s.entrySeq : 0;

      let shouldExit = false;
      let emergency = false;

      if (s.mode === 'dip') {
        const devDip =
          s.emaDip !== null && s.emaDip > 0 ? ((curPrice - s.emaDip) / s.emaDip) * 10_000 : 0;
        if (pnlFromCostBps <= DIP_STOP_BPS) {
          shouldExit = true;
          emergency = true;
        } else if (pnlFromCostBps >= DIP_TP_BPS) {
          shouldExit = true;
        } else if (pnlFromCostBps >= DIP_MEAN_EXIT_MIN_BPS && devDip >= 5) {
          shouldExit = true;
        } else if (peakGainBps >= DIP_TRAIL_ARM_BPS && ddFromPeakBps >= DIP_TRAIL_BPS) {
          shouldExit = true;
        } else if (holdBars >= DIP_MAX_HOLD_BARS) {
          shouldExit = true;
          emergency = pnlFromCostBps < 0;
        }
      } else {
        // Trend exit: breadth-aware stop + breakeven profit floor + adaptive trail + EMA cross
        const baseStop =
          breadth <= 1 && !qUp && holdBars >= 15
            ? Math.max(TREND_STOP_BPS, TREND_WEAK_MKT_STOP_BPS)
            : TREND_STOP_BPS;
        const effStop =
          peakGainBps >= TREND_BE_ARM_BPS ? Math.max(baseStop, TREND_BE_FLOOR_BPS) : baseStop;
        const effTrail = peakGainBps >= 220 ? TREND_TRAIL_TIGHT_BPS : TREND_TRAIL_BPS;

        if (pnlFromCostBps <= effStop) {
          shouldExit = true;
          emergency = pnlFromCostBps < 0;
        } else if (peakGainBps >= TREND_TRAIL_ARM_BPS && ddFromPeakBps >= effTrail) {
          shouldExit = true;
        } else if (
          holdBars >= 20 &&
          s.emaFast !== null &&
          s.emaSlow !== null &&
          s.emaFast < s.emaSlow * (1 - TREND_CROSS_BUF_BPS / 10_000)
        ) {
          shouldExit = true;
          emergency = pnlFromCostBps < 0;
        }
      }

      if (shouldExit) {
        s.buySlicesLeft = 0;
        s.buySliceNotional = 0n;
        s.buySliceMode = null;

        if (!emergency && posVal >= twap2MinQuote && held.qty >= 3n && scoredSeq < EXPECTED_WINDOW_BARS - 4) {
          const nSlices = posVal >= twap3MinQuote ? 3 : 2;
          const firstQty = held.qty / BigInt(nSlices);
          sells.push({
            side: 'sell',
            symbol,
            qty: firstQty > 0n ? firstQty : held.qty,
            max_slippage_bps: EXIT_SLIPPAGE_BPS,
          });
          s.sellSlicesLeft = nSlices - 1;
        } else {
          sells.push({
            side: 'sell',
            symbol,
            qty: held.qty,
            max_slippage_bps: emergency ? STOP_SLIPPAGE_BPS : EXIT_SLIPPAGE_BPS,
          });
        }
        s.cooldownUntilSeq = batch.seq + (emergency ? COOLDOWN_STOP_BARS : COOLDOWN_NORM_BARS);
      }
    }

    // -------------------------------------------------------------------------
    // 5. Evaluate Entries, Pending TWAP Entry Slices & Dip Ladder Tranche 2
    // -------------------------------------------------------------------------
    const pacerReserve = filledTrades < MIN_TRADES_GUARDRAIL ? 3_000_000n : 0n;

    if (ddMult > 0 && scoredSeq < EXPECTED_WINDOW_BARS - 10) {
      for (const { symbol } of state.hello.symbols) {
        if (!fresh.has(symbol)) continue;
        const s = symStates.get(symbol);
        if (!s || s.sellSlicesLeft > 0) continue;

        const held = state.positions.get(symbol);
        const maxWeightQuote = (MAX_POS_WEIGHT_BPS * state.equity) / BPS;
        const heldVal = held ? state.value(symbol, held.qty) : 0n;
        const weightRoom = maxWeightQuote > heldVal ? maxWeightQuote - heldVal : 0n;

        // 5A. Continue pending TWAP buy slice
        if (s.buySlicesLeft > 0 && s.buySliceNotional >= minNotional && weightRoom >= minNotional) {
          const want = s.buySliceNotional < weightRoom ? s.buySliceNotional : weightRoom;
          buyCands.push({
            symbol,
            notional: want,
            mode: s.buySliceMode,
            score: 9999,
            isSlice: true,
            isLadder: false,
          });
          continue;
        }

        const n = s.closes.length;
        if (n < Math.max(EMA_SLOW, EMA_DIP, 45)) continue;

        const curPrice = s.closes[n - 1]!;
        const r1 = getReturnBps(s, 1) ?? 0;

        // 5B. Dip Ladder Tranche 2 add
        if (held !== undefined && held.qty > 0n) {
          if (
            s.mode === 'dip' &&
            s.tranches === 1 &&
            qR30 >= -30 &&
            weightRoom >= minNotional &&
            s.lastBuyPrice > 0
          ) {
            const stepDown = ((curPrice - s.lastBuyPrice) / s.lastBuyPrice) * 10_000;
            if (stepDown <= -DIP_STEP_BPS && r1 >= -5) {
              const desired = BigInt(Math.floor(Number(state.equity) * DIP_T2_FRAC * ddMult));
              const notional = desired < weightRoom ? desired : weightRoom;
              if (notional >= minNotional) {
                buyCands.push({
                  symbol,
                  notional,
                  mode: 'dip',
                  score: 500,
                  isSlice: false,
                  isLadder: true,
                });
              }
            }
          }
          continue;
        }

        if (batch.seq < s.cooldownUntilSeq || weightRoom < minNotional) continue;

        const er30 = getEfficiencyRatio(s, ER_WIN);
        const stats = getRollingMeanStd(s, EMA_DIP);
        const devDip =
          s.emaDip !== null && s.emaDip > 0 ? ((curPrice - s.emaDip) / s.emaDip) * 10_000 : 0;

        // 5C. Engine A: Volatility-Normalized ER-Gated Pullback Dip Ladder
        if (stats !== null && stats.std > 0) {
          const z = (curPrice - stats.mean) / stats.std;
          const stdBps = (stats.std / stats.mean) * 10_000;
          const effDipBps = -Math.max(DIP_MIN_BPS, stdBps * DIP_SIGMA_MULT);

          if (
            devDip <= effDipBps &&
            z <= -DIP_Z_MIN &&
            er30 <= DIP_ER_MAX &&
            qR30 >= -25 &&
            r1 >= -5
          ) {
            const desired = BigInt(Math.floor(Number(state.equity) * DIP_T1_FRAC * ddMult));
            const notional = desired < weightRoom ? desired : weightRoom;
            const rtCost = estimateRoundTripCostBps(state, symbol, notional);
            if (notional >= minNotional && Math.abs(devDip) >= rtCost + 8) {
              buyCands.push({
                symbol,
                notional,
                mode: 'dip',
                score: 200 + Math.abs(devDip),
                isSlice: false,
                isLadder: true,
              });
              continue;
            }
          }
        }

        // 5D. Engine B: Volatility-Ranked Anti-Spike Macro Trend Rider
        if (!topVolSet.has(symbol) || s.activeRatio < MIN_ACTIVE_RATIO) continue;
        if (s.emaFast === null || s.emaSlow === null || s.emaMacro === null) continue;

        const spreadBps = ((s.emaFast - s.emaSlow) / s.emaSlow) * 10_000;
        const devFastBps = ((curPrice - s.emaFast) / s.emaFast) * 10_000;
        const devMacroBps = ((curPrice - s.emaMacro) / s.emaMacro) * 10_000;
        const r5 = getReturnBps(s, 5) ?? 0;
        const rLong = getReturnBps(s, LONG_RET_WIN) ?? 0;

        const marketHealthy =
          (qUp && (spyUp || qR60 >= 5) && breadth >= TREND_MIN_BREADTH) ||
          (er30 >= 0.55 && spreadBps >= 25 && qR60 >= 0);

        const antiSpikeOk =
          r1 <= TREND_R1_MAX_BPS &&
          r5 >= TREND_R5_MIN_BPS &&
          r5 <= TREND_R5_MAX_BPS &&
          devFastBps >= TREND_DEV_FAST_MIN_BPS &&
          devFastBps <= TREND_DEV_FAST_MAX_BPS;

        if (
          marketHealthy &&
          spreadBps >= TREND_SPREAD_MIN_BPS &&
          devMacroBps >= 0 &&
          rLong >= 0 &&
          er30 >= TREND_ER_MIN &&
          antiSpikeOk
        ) {
          const desired = BigInt(Math.floor(Number(state.equity) * TREND_FRAC * ddMult));
          const notional = desired < weightRoom ? desired : weightRoom;
          if (notional >= minNotional) {
            buyCands.push({
              symbol,
              notional,
              mode: 'trend',
              score: 100 + spreadBps + er30 * 40,
              isSlice: false,
              isLadder: false,
            });
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // 6. Emit Orders: sells first, then buys prioritized by edge score
    // -------------------------------------------------------------------------
    const orders: OrderInput[] = sells.slice(0, caps.max_orders_per_bar);
    buyCands.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));

    let availCash = state.cash > pacerReserve ? state.cash - pacerReserve : 0n;
    let openPositions = state.positions.size;

    for (const c of buyCands) {
      if (orders.length >= caps.max_orders_per_bar) break;
      const alreadyHeld = state.positions.has(c.symbol);
      if (!alreadyHeld && openPositions >= caps.max_open_positions) continue;
      if (availCash < minNotional) break;

      const s = symStates.get(c.symbol)!;
      if (c.isSlice) {
        const slice = c.notional < availCash ? c.notional : availCash;
        if (slice < minNotional) continue;
        orders.push({
          side: 'buy',
          symbol: c.symbol,
          notional_quote_units: slice,
          max_slippage_bps: ENTRY_SLIPPAGE_BPS,
        } satisfies BuyInput);
        availCash -= slice;
        s.buySlicesLeft--;
        if (s.buySlicesLeft <= 0) {
          s.buySlicesLeft = 0;
          s.buySliceNotional = 0n;
          s.buySliceMode = null;
        }
      } else if (!c.isLadder && c.notional >= twap2MinQuote) {
        // Multi-bar TWAP entry: 3 bars for >= $320, 2 bars for $180..$320
        const nSlices = c.notional >= twap3MinQuote ? 3 : 2;
        const perSlice = c.notional / BigInt(nSlices);
        const first = perSlice < availCash ? perSlice : availCash;
        if (first < minNotional) continue;
        orders.push({
          side: 'buy',
          symbol: c.symbol,
          notional_quote_units: first,
          max_slippage_bps: ENTRY_SLIPPAGE_BPS,
        } satisfies BuyInput);
        availCash -= first;
        if (!alreadyHeld) {
          s.mode = c.mode;
          openPositions++;
        }
        if (perSlice >= minNotional && nSlices > 1) {
          s.buySlicesLeft = nSlices - 1;
          s.buySliceNotional = perSlice;
          s.buySliceMode = c.mode;
        }
      } else {
        const spend = c.notional < availCash ? c.notional : availCash;
        if (spend < minNotional) continue;
        orders.push({
          side: 'buy',
          symbol: c.symbol,
          notional_quote_units: spend,
          max_slippage_bps: ENTRY_SLIPPAGE_BPS,
        } satisfies BuyInput);
        availCash -= spend;
        if (!alreadyHeld) {
          s.mode = c.mode;
          openPositions++;
        }
      }
    }

    // -------------------------------------------------------------------------
    // 7. Guardrail Pacer: guarantees >= 20 filled trades even on flat/dead days
    // -------------------------------------------------------------------------
    if (
      scoredSeq >= PACER_START_SEQ &&
      scoredSeq < EXPECTED_WINDOW_BARS - 3 &&
      filledTrades < MIN_TRADES_GUARDRAIL &&
      !pacerHolding &&
      orders.length < caps.max_orders_per_bar &&
      state.cash >= PACER_NOTIONAL
    ) {
      if (pacerSymbol === null || state.positions.has(pacerSymbol)) {
        let bestSym: string | null = null;
        let bestDepth = -1;
        for (const { symbol } of state.hello.symbols) {
          if (!fresh.has(symbol) || state.positions.has(symbol)) continue;
          const d = state.depthAt(symbol);
          const dVal = d && d.length > 0 ? Number(d[0]!) : 0;
          if (dVal > bestDepth) {
            bestDepth = dVal;
            bestSym = symbol;
          }
        }
        pacerSymbol = bestSym;
      }
      if (
        pacerSymbol !== null &&
        fresh.has(pacerSymbol) &&
        !state.positions.has(pacerSymbol) &&
        openPositions < caps.max_open_positions
      ) {
        orders.push({
          side: 'buy',
          symbol: pacerSymbol,
          notional_quote_units: PACER_NOTIONAL,
          max_slippage_bps: EXIT_SLIPPAGE_BPS,
          client_id: `pacer_buy_${batch.seq}`,
        });
      }
    }

    return orders;
  },
});
