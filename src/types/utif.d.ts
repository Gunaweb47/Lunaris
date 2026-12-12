declare module 'utif' {
  export interface Ifd {
    width: number;
    height: number;
    [tag: string]: unknown;
  }

  export function decode(buffer: ArrayBuffer): Ifd[];
  export function decodeImage(buffer: ArrayBuffer, ifd: Ifd, ifds?: Ifd[]): void;
  export function toRGBA8(ifd: Ifd): Uint8Array;
}
