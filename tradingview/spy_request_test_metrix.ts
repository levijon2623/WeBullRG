// SPY REQUEST TEST for Webull Desktop's 'metrix' API (user 2026-12-09). Drawing works (draw_test_metrix.ts); the SPY
// data request is what breaks (it throws, stopping onBar before anything is drawn). This tries several symbol formats and
// timeframes, each inside try / catch, and prints each result or the error text in a label above the last bar.
import { Color, CHART_SYMBOL, CustomIndicator, SecuritySymbol } from 'metrix';
import type { Bar, CustomIndicatorOptions, PlotShapeHandle } from 'metrix';

export const SECURITY_SYMBOL: SecuritySymbol = CHART_SYMBOL;

const REQ = { lookahead: 'lookahead_off' as const, gaps: 'gaps_off' as const };
const SYMS = ['AMEX:SPY', 'ARCA:SPY', 'NYSEARCA:SPY', 'NYSE:SPY', 'NASDAQ:SPY', 'SPY'];
const TFS = ['1D', '1'];

class SpyRequestTest extends CustomIndicator {
    private readonly lbl: PlotShapeHandle;
    private readonly defineErr: string[] = [];

    constructor(options: CustomIndicatorOptions) {
        super(options);
        this.defineIndicator('SPY REQUEST TEST', 'SPY-REQ', true);
        for (const s of SYMS) {
            for (const tf of TFS) {
                try {
                    this.defineSecurityRequest(s as SecuritySymbol, tf, ['close'], REQ);
                } catch (e) {
                    this.defineErr.push(`def ${s} ${tf}: ${String(e).slice(0, 40)}`);
                }
            }
        }
        this.lbl = this.definePlotShape('req-label', {
            title: 'req',
            style: 'labeldown',
            location: 'absolute',
            size: 'normal',
            color: '#1565C0',
            textcolor: Color.White,
        });
    }

    onBar(bar: Bar): void {
        this.bar = bar;
        const parts: string[] = [];
        for (const s of SYMS) {
            for (const tf of TFS) {
                try {
                    const r = this.requestSecurity(s as SecuritySymbol, tf, ['close'], REQ);
                    const v = r && Number.isFinite(r.close) ? (r.close as number).toFixed(2) : 'NaN';
                    parts.push(`${s} ${tf}=${v}`);
                } catch (e) {
                    parts.push(`${s} ${tf} ERR ${String(e).slice(0, 30)}`);
                }
            }
        }
        const text = (this.defineErr.length ? this.defineErr.join(' / ') + ' || ' : '') + parts.join(' | ');
        this.lbl(true, { id: 'req-label-1', y: bar.high, index: bar.index, text });
    }
}

export default SpyRequestTest;
