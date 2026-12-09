// SPY strikes on an ES chart -- WEBULL DESKTOP indicator (TypeScript, 'metrix' library), user 2026-12-09.
// Cross-symbol data does NOT work in Webull's indicator host (every SPY requestSecurity variant stopped the script before
// anything drew; draw_test_metrix.ts proved lines and labels themselves render). So this uses ONLY the ES chart:
//   SPY-equivalent price = ES close / RATIO;  nearest SPY strikes around it;  each line at strike x RATIO.
// RATIO = ES / SPY at the same moment. Set it during regular hours (e.g. ES 7,220.75 / SPY 724.36 = 9.968) and refresh it
// every few days -- it drifts slowly with the futures carry, and JUMPS on SPY's quarterly ex-dividend days (~0.2-0.3%,
// ~15-20 ES points): always reset it the morning after an ex-dividend date.
import { CHART_SYMBOL, Color, CustomIndicator, LineExtend, LineStyle, SecuritySymbol } from 'metrix';
import type { Bar, CustomIndicatorOptions, PlotShapeHandle } from 'metrix';

export const SECURITY_SYMBOL: SecuritySymbol = CHART_SYMBOL;

// ----------------------------- settings (edit here)
const RATIO = 9.968;                   // ES / SPY at the same moment -- UPDATE (see above)
const STRIKES_EACH_SIDE = 10;          // $1 SPY strikes above and below
const STRIKE_STEP = 1;                 // SPY strike spacing ($)
const BIG_EVERY = 5;                   // highlight every $5
const LOOKBACK_BARS = 60;              // how far left each line reaches
const COLOR_BIG = '#FF9800';
const COLOR_SMALL = '#9E9E9E';

class SpyStrikesOnEs extends CustomIndicator {
    // Webull draws a line with its GROUP's style (per-call colour / width / style are ignored -- 12-09 screenshot), so the
    // $5 strikes get their own group.
    private readonly lineGroup: number;
    private readonly bigGroup: number;
    private readonly strikeLabel: PlotShapeHandle;
    private readonly statusLabel: PlotShapeHandle;

    constructor(options: CustomIndicatorOptions) {
        super(options);
        this.defineIndicator('SPY Strikes on ES', 'SPY-K-ES', true);
        this.lineGroup = this.defineLine('spy-strike-line', {
            color: COLOR_SMALL,
            lineWidth: 1,
            lineType: LineStyle.Dashed,
            extend: LineExtend.None,
        });
        this.bigGroup = this.defineLine('spy-strike-line-5', {
            color: COLOR_BIG,
            lineWidth: 2,
            lineType: LineStyle.Solid,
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
        const spyNow = bar.close / RATIO;
        const center = Math.round(spyNow / STRIKE_STEP) * STRIKE_STEP;

        for (let k = -STRIKES_EACH_SIDE; k <= STRIKES_EACH_SIDE; k++) {
            const strike = center + k * STRIKE_STEP;
            const level = strike * RATIO;
            const big = Math.abs(strike / BIG_EVERY - Math.round(strike / BIG_EVERY)) < 1e-9;
            const id = `spy-k-${Math.round(strike * 100)}`;     // stable per strike: the line moves with the bars

            this.line(
                big ? this.bigGroup : this.lineGroup,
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
            y: bar.high,
            index: bar.index,
            text: `SPY~${spyNow.toFixed(2)}  ratio ${RATIO}`,
        });
    }
}

export default SpyStrikesOnEs;
