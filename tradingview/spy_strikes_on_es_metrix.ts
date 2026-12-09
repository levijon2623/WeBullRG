// SPY strikes on an ES chart -- WEBULL DESKTOP indicator (TypeScript, 'metrix' library), user 2026-12-09.
// Built on the API calls of Webull AI's draft ("Vegas"), which compiled but drew nothing visible: it plotted RAW SPY
// strikes (~690) on the ES chart (~6,900), so every line was ~6,000 points off-screen. Fixes:
//   * ES level = SPY strike x ratio, ratio = ES daily close / SPY daily close (same request type, so the pair is
//     consistent and live while the day's bar is open);
//   * strikes centred on the CURRENT SPY-equivalent price (chart close / ratio), not SPY's daily close;
//   * every $1 strike +-N, $5 strikes highlighted;
//   * a status label on the latest bar shows the ratio (or what is missing), so a silent failure is visible;
//   * SPY is requested under two exchange prefixes; whichever returns a price is used.
import {
    CHART_SYMBOL,
    Color,
    CustomIndicator,
    LineExtend,
    LineStyle,
    SecuritySymbol,
} from 'metrix';
import type { Bar, CustomIndicatorOptions, PlotShapeHandle } from 'metrix';

/** Follow the main chart symbol (ES). */
export const SECURITY_SYMBOL: SecuritySymbol = CHART_SYMBOL;

// ----------------------------- settings (edit here)
const STRIKES_EACH_SIDE = 10;          // $1 strikes above and below
const STRIKE_STEP = 1;                 // SPY strike spacing ($)
const BIG_EVERY = 5;                   // highlight every $5
const LOOKBACK_BARS = 60;              // how far left each line reaches
const COLOR_BIG = '#FF9800';
const COLOR_SMALL = '#9E9E9E';

const REQ = { lookahead: 'lookahead_off' as const, gaps: 'gaps_off' as const };

class SpyStrikesOnEs extends CustomIndicator {
    private readonly spyA: SecuritySymbol = 'NASDAQ:SPY';
    private readonly spyB: SecuritySymbol = 'AMEX:SPY';
    private readonly lineGroup: number;
    private readonly strikeLabel: PlotShapeHandle;
    private readonly statusLabel: PlotShapeHandle;

    constructor(options: CustomIndicatorOptions) {
        super(options);
        this.defineIndicator('SPY Strikes on ES', 'SPY-K-ES', true);

        // the same daily close for both sides of the ratio
        this.defineSecurityRequest(CHART_SYMBOL, '1D', ['close'], REQ);
        this.defineSecurityRequest(this.spyA, '1D', ['close'], REQ);
        this.defineSecurityRequest(this.spyB, '1D', ['close'], REQ);

        this.lineGroup = this.defineLine('spy-strike-line', {
            color: COLOR_SMALL,
            lineWidth: 1,
            lineType: LineStyle.Dashed,
            extend: LineExtend.None,
        });

        this.strikeLabel = this.definePlotShape('spy-strike-label', {
            title: 'SPY strike',
            style: 'labeldown',
            location: 'absolute',
            size: 'small',
            color: COLOR_BIG,
            textcolor: Color.White,
        });

        this.statusLabel = this.definePlotShape('spy-strike-status', {
            title: 'SPY strikes status',
            style: 'labeldown',
            location: 'absolute',
            size: 'small',
            color: '#455A64',
            textcolor: Color.White,
        });
    }

    onBar(bar: Bar): void {
        this.bar = bar;

        const esDay = this.requestSecurity(CHART_SYMBOL, '1D', ['close'], REQ);
        const spyA = this.requestSecurity(this.spyA, '1D', ['close'], REQ);
        const spyB = this.requestSecurity(this.spyB, '1D', ['close'], REQ);

        const spyDay = Number.isFinite(spyA.close) ? (spyA.close as number)
            : Number.isFinite(spyB.close) ? (spyB.close as number) : NaN;
        const esClose = Number.isFinite(esDay.close) ? (esDay.close as number) : NaN;

        if (!Number.isFinite(spyDay) || !Number.isFinite(esClose) || spyDay <= 0) {
            this.statusLabel(true, {
                id: 'spy-k-status',
                y: bar.close,
                index: bar.index,
                text: !Number.isFinite(spyDay) ? 'SPY data missing' : 'ES daily close missing',
            });
            return;
        }

        const ratio = esClose / spyDay;                       // ES points per SPY dollar (~10)
        const spyNow = bar.close / ratio;                      // current SPY-equivalent of the chart price
        const center = Math.round(spyNow / STRIKE_STEP) * STRIKE_STEP;

        for (let k = -STRIKES_EACH_SIDE; k <= STRIKES_EACH_SIDE; k++) {
            const strike = center + k * STRIKE_STEP;
            const level = strike * ratio;
            const big = Math.abs(strike / BIG_EVERY - Math.round(strike / BIG_EVERY)) < 1e-9;
            const id = `spy-k-${Math.round(strike * 100)}`;     // stable per strike: the line moves with the bars

            this.line(
                this.lineGroup,
                id,
                bar.index - LOOKBACK_BARS,
                level,
                bar.index + 5,
                level,
                big ? COLOR_BIG : COLOR_SMALL,
                big ? 2 : 1,
                big ? LineStyle.Solid : LineStyle.Dashed,
                LineExtend.None,
            );

            if (big) {
                this.strikeLabel(true, {
                    id: `${id}-label`,
                    y: level,
                    index: bar.index + 5,
                    text: `SPY ${strike.toFixed(0)}`,
                });
            }
        }

        this.statusLabel(true, {
            id: 'spy-k-status',
            y: (center + STRIKES_EACH_SIDE * STRIKE_STEP + 1) * ratio,
            index: bar.index,
            text: `ES/SPY ${ratio.toFixed(4)}`,
        });
    }
}

export default SpyStrikesOnEs;
