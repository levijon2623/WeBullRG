// DIAGNOSTIC for Webull Desktop's 'metrix' indicator API (user 2026-12-09): which step fails in SPY-strikes-on-ES?
// Put it on the ES chart. On the latest bar it draws:
//   1. a label at the chart price saying what each data request returned   -> do labels render? does SPY arrive?
//   2. one horizontal test line at the chart price                          -> do lines render?
// SECURITY_SYMBOL is set to SPY here (the host may pre-fetch ONLY the symbol named there). If the label reads
// "spyA NaN spyB NaN", try the other prefix in SECURITY_SYMBOL, or whatever Webull's symbol search shows for SPY.
import { Color, CustomIndicator, LineExtend, LineStyle, SecuritySymbol } from 'metrix';
import type { Bar, CustomIndicatorOptions, PlotShapeHandle } from 'metrix';

export const SECURITY_SYMBOL: SecuritySymbol = 'NASDAQ:SPY';

const REQ = { lookahead: 'lookahead_off' as const, gaps: 'gaps_off' as const };

class SpyDiag extends CustomIndicator {
    private readonly lineGroup: number;
    private readonly diagLabel: PlotShapeHandle;

    constructor(options: CustomIndicatorOptions) {
        super(options);
        this.defineIndicator('SPY strikes DIAG', 'SPY-DIAG', true);
        this.defineSecurityRequest('NASDAQ:SPY', '1D', ['close'], REQ);
        this.defineSecurityRequest('AMEX:SPY', '1D', ['close'], REQ);
        this.lineGroup = this.defineLine('diag-line', {
            color: '#FF9800',
            lineWidth: 2,
            lineType: LineStyle.Solid,
            extend: LineExtend.None,
        });
        this.diagLabel = this.definePlotShape('diag-label', {
            title: 'diag',
            style: 'labeldown',
            location: 'absolute',
            size: 'normal',
            color: '#C62828',
            textcolor: Color.White,
        });
    }

    onBar(bar: Bar): void {
        this.bar = bar;
        const a = this.requestSecurity('NASDAQ:SPY', '1D', ['close'], REQ);
        const b = this.requestSecurity('AMEX:SPY', '1D', ['close'], REQ);
        const fa = Number.isFinite(a.close) ? (a.close as number).toFixed(2) : 'NaN';
        const fb = Number.isFinite(b.close) ? (b.close as number).toFixed(2) : 'NaN';

        this.line(this.lineGroup, 'diag-test', bar.index - 30, bar.close, bar.index, bar.close,
                  '#FF9800', 2, LineStyle.Solid, LineExtend.None);

        this.diagLabel(true, {
            id: 'diag-label',
            y: bar.close,
            index: bar.index,
            text: `chart ${bar.close.toFixed(2)} | spyA ${fa} | spyB ${fb}`,
        });
    }
}

export default SpyDiag;
